"""Does chatter lead price? Two small, honest analyses on the per-bar feature table.

1. Lead/lag. Cross-correlation between the change in decayed sentiment and the bar return,
   at lags -6..+6 bars, pooled over the symbols of one exchange.

       corr(dsent at bar n, ret at bar n+k)      k > 0: sentiment moves first
                                                 k < 0: price moves first

   Every series is z-scored per symbol before pooling. Because the stocks of one exchange move
   together, the effective sample is the number of bar *times*, not rows, which sets the
   analytic noise band (+-1.96 / sqrt(n_times)). A circular-shift null (each symbol's sentiment
   series is rolled by a random offset, keeping its own autocorrelation) gives a second noise
   level that does not rely on the normal approximation.

2. Event study. A "buzz spike" is a bar with mention_z >= 2 and at least 3 posts. Spikes that
   follow another kept spike within 6 bars are merged away (the first one is kept). For every
   kept spike the cumulative log return from that bar's CLOSE to the close h bars later
   (h = 1..12) is averaged, split by the sign of the bar's sentiment, with a bootstrap
   interval over events, and set against the same average over all in-window bars.

Everything works on one DataFrame (``bar_features.parquet``). Lags and horizons count trading
bars of a symbol, so the overnight gap between two sessions is one bar like any other.
Only bars from ``cutoff`` on (window start + 1 day, the days that carry social data) are used.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import pandas as pd

LAGS: list[int] = list(range(-6, 7))
HORIZONS: list[int] = list(range(1, 13))
N_BOOT_NULL = 500
N_BOOT_EVENTS = 2000
Z_MIN = 2.0
MIN_MENTIONS = 3
MERGE_BARS = 6
EXAMPLE_HORIZON = 6
MAX_EXAMPLES = 5

# series name -> column holding the decayed sentiment level (per source: sent_decay_<source>)
SENT_COLS = {"social": "sent_decay", "news": "news_sent_decay"}


# ---------------------------------------------------------------------------------------
# small numeric helpers
# ---------------------------------------------------------------------------------------
def _zscore(a: np.ndarray) -> np.ndarray:
    """z-score over the finite values; an (almost) constant series becomes all NaN."""
    a = np.asarray(a, dtype=float)
    ok = np.isfinite(a)
    if ok.sum() < 3:
        return np.full(a.shape, np.nan)
    sd = a[ok].std()
    if not sd > 1e-12:
        return np.full(a.shape, np.nan)
    return (a - a[ok].mean()) / sd


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return float("nan")
    x, y = x[ok] - x[ok].mean(), y[ok] - y[ok].mean()
    den = math.sqrt(float((x * x).sum() * (y * y).sum()))
    return float((x * y).sum() / den) if den > 0 else float("nan")


def cross_correlation(xs: Sequence[np.ndarray], rs: Sequence[np.ndarray], lags: Sequence[int] = LAGS) -> np.ndarray:
    """Pooled corr(x[n], r[n+k]) for every k in ``lags``.

    ``xs`` and ``rs`` hold one array per symbol (same length and bar order within a symbol).
    k > 0 pairs the sentiment change with LATER returns, k < 0 with EARLIER returns. Pairs are
    formed inside each symbol only and then pooled.
    """
    out = np.full(len(lags), np.nan)
    for i, k in enumerate(lags):
        xa, ra = [], []
        for x, r in zip(xs, rs):
            n = min(len(x), len(r))
            if abs(k) >= n:
                continue
            if k >= 0:
                xa.append(x[: n - k])
                ra.append(r[k:n])
            else:
                xa.append(x[-k:n])
                ra.append(r[: n + k])
        if xa:
            out[i] = _pearson(np.concatenate(xa), np.concatenate(ra))
    return out


def circular_shift_null(xs: Sequence[np.ndarray], rs: Sequence[np.ndarray], lags: Sequence[int] = LAGS,
                        n_boot: int = N_BOOT_NULL, seed: int = 0) -> np.ndarray:
    """(n_boot, n_lags) cross-correlations after rolling every symbol's ``xs`` by a random offset.

    Rolling keeps each series' own autocorrelation and its relation to the calendar, and destroys
    only its timing against the returns, which is exactly what a lead/lag claim rests on."""
    rng = np.random.default_rng(seed)
    out = np.full((n_boot, len(lags)), np.nan)
    for b in range(n_boot):
        shifted = [np.roll(x, int(rng.integers(1, len(x)))) if len(x) > 1 else x for x in xs]
        out[b] = cross_correlation(shifted, rs, lags)
    return out


def null_quantile(null: np.ndarray, q: float = 95.0) -> float:
    """q-th percentile, over shuffles, of the LARGEST |corr| across all lags of that shuffle.

    The verdict looks at the strongest lag, so the noise level must be the one of a maximum over
    lags (family-wise), not of a single lag; otherwise one of 13 lags clears it by chance ~1 in 2."""
    a = np.abs(np.asarray(null, dtype=float))
    if a.ndim == 1:
        a = a[None, :]
    ok = np.isfinite(a).any(axis=1)
    if not ok.any():
        return float("nan")
    vals = np.nanmax(a[ok], axis=1)
    return float(np.percentile(vals, q))


def sidak_band(n_times: int, n_lags: int, alpha: float = 0.05) -> float:
    """Analytic |corr| threshold for the max over ``n_lags`` lags (Sidak), white-noise approximation."""
    from scipy.stats import norm
    a1 = 1 - (1 - alpha) ** (1 / max(n_lags, 1))
    return float(norm.ppf(1 - a1 / 2) / math.sqrt(n_times))


def peak(lags: Sequence[int], corrs: Sequence[float], direction: int) -> dict | None:
    """Lag with the largest |corr| among lags k > 0 (direction=+1) or k < 0 (direction=-1)."""
    best = None
    for k, c in zip(lags, corrs):
        if c is None or not math.isfinite(c) or k * direction <= 0:
            continue
        if best is None or abs(c) > abs(best["corr"]):
            best = {"lag": int(k), "corr": float(c)}
    return best


def _bars(n: int) -> str:
    return f"{n} bar" if n == 1 else f"{n} bars"


def _sg(x: float, d: int = 2) -> str:
    """Signed number in plain ASCII, so the sentences survive any console encoding."""
    return f"{x:+.{d}f}"


# ---------------------------------------------------------------------------------------
# 1. lead / lag
# ---------------------------------------------------------------------------------------
def _symbol_panel(d: pd.DataFrame, col: str, z: bool = True) -> list[np.ndarray]:
    out = []
    for _, g in d.groupby("symbol", sort=True):
        a = g[col].to_numpy(dtype=float) if col in g else np.full(len(g), np.nan)
        out.append(_zscore(a) if z else a)
    return out


def lead_lag_verdict(lags: Sequence[int], corrs: Sequence[float], threshold: float) -> str:
    """One plain-English sentence about retail (social) sentiment against price."""
    lead, lag = peak(lags, corrs, +1), peak(lags, corrs, -1)
    if lead is None and lag is None:
        return "There was too little overlapping data to say whether sentiment leads price or the other way round."
    parts: list[str] = []
    if lag is not None:
        n, c = -lag["lag"], lag["corr"]
        if abs(c) > threshold:
            move = "price rises are followed by sentiment rises" if c > 0 else "price rises are followed by sentiment falls"
            parts.append(f"Price leads retail sentiment by {_bars(n)} (corr {_sg(c)}, above the noise band), so {move}")
        else:
            parts.append(f"price does not lead retail sentiment (strongest corr {_sg(c)} at {_bars(n)} back, within the noise band)")
    if lead is not None:
        n, c = lead["lag"], lead["corr"]
        if abs(c) > threshold:
            move = "sentiment rises are followed by price rises" if c > 0 else "sentiment rises are followed by price falls"
            parts.append(f"sentiment leads price by {_bars(n)} (corr {_sg(c)}, above the noise band), so {move}")
        else:
            parts.append(f"sentiment does not lead price (strongest corr {_sg(c)} at {_bars(n)} ahead, within the noise band)")
    here = corrs[list(lags).index(0)] if 0 in lags else float("nan")
    if math.isfinite(here) and abs(here) > threshold:
        parts.append(f"the two also move together within the same bar (corr {_sg(here)}, above the noise band)")
    text = "; ".join(parts)
    return text[0].upper() + text[1:] + "."


def lead_lag(feat: pd.DataFrame, exchange: str, sources: Sequence[str], cutoff: pd.Timestamp,
             n_boot: int = N_BOOT_NULL, seed: int = 0) -> dict:
    """Lead/lag result for one exchange (the ``leadlag.json`` entry).

    ``cutoff`` is the first in-window bar (window start + 1 day). Changes in sentiment are taken
    on the full per-symbol series first, so the first in-window bar has a real previous value.
    """
    d = feat[feat["exchange"] == exchange].sort_values(["symbol", "close_utc"]).copy()
    names = {"social": "social"}
    cols = {"social": SENT_COLS["social"]}
    for src in sources:
        col, mcol = f"sent_decay_{src}", f"mentions_{src}"
        # only sources that actually posted in the window get a series (an all-zero one says nothing)
        if col in d and mcol in d and d.loc[d["close_utc"] >= cutoff, mcol].fillna(0).sum() > 0:
            names[str(src)], cols[str(src)] = str(src), col
    names["news"], cols["news"] = "news", SENT_COLS["news"]
    for k, col in cols.items():
        d[f"d_{k}"] = d.groupby("symbol")[col].diff() if col in d else np.nan
    d = d[d["close_utc"] >= cutoff]
    n_times = int(d["close_utc"].nunique())
    lags = list(LAGS)
    out: dict[str, Any] = {"lags": lags, "series": {}, "band": float("nan"), "bootstrap95": float("nan"),
                           "n_times": n_times, "verdict": ""}
    if d.empty or n_times < 5:
        out["series"] = {names[k]: [float("nan")] * len(lags) for k in names}
        out["verdict"] = "Not enough in-window bars to measure a lead or lag."
        return out
    rs = _symbol_panel(d, "ret_1")
    band = sidak_band(n_times, len(lags))
    null95: dict[str, float] = {}
    for k, name in names.items():
        xs = _symbol_panel(d, f"d_{k}")
        out["series"][name] = cross_correlation(xs, rs, lags).tolist()
        null95[name] = null_quantile(circular_shift_null(xs, rs, lags, n_boot, seed))
    out["band"] = float(band)
    out["bootstrap95"] = null95["social"]
    out["bootstrap95_by_series"] = null95
    out["n_rows"] = int(len(d))
    social = out["series"]["social"]
    thr = max(band, null95["social"]) if math.isfinite(null95["social"]) else band
    out["threshold"] = float(thr)
    out["lead"] = peak(lags, social, +1)
    out["lag"] = peak(lags, social, -1)
    out["verdict"] = lead_lag_verdict(lags, social, thr)
    return out


# ---------------------------------------------------------------------------------------
# 2. event study
# ---------------------------------------------------------------------------------------
def forward_log_returns(close: np.ndarray, horizons: Sequence[int] = HORIZONS) -> np.ndarray:
    """(n_bars, n_horizons): log(close[n+h] / close[n]), NaN where bar n+h does not exist.

    The return starts at the close of bar n, so the move INTO bar n (its own return) is never
    part of it."""
    c = np.asarray(close, dtype=float)
    out = np.full((len(c), len(horizons)), np.nan)
    for j, h in enumerate(horizons):
        if h < len(c):
            with np.errstate(divide="ignore", invalid="ignore"):
                out[:-h, j] = np.log(c[h:] / c[:-h])
    return out


def detect_events(g: pd.DataFrame, cutoff: pd.Timestamp, z_min: float = Z_MIN, min_mentions: int = MIN_MENTIONS,
                  merge_bars: int = MERGE_BARS) -> np.ndarray:
    """Row positions (in ``g``, ONE symbol sorted by close_utc) of the kept buzz spikes.

    A candidate has mention_z >= z_min, mentions >= min_mentions and sits in the window. Walking
    forward, a candidate within ``merge_bars`` bars of the last KEPT spike is dropped, so the
    first spike of a burst is the one that stays and a long burst yields one event per
    ``merge_bars``-plus-one bars."""
    z = g["mention_z"].to_numpy(dtype=float)
    m = g["mentions"].to_numpy(dtype=float)
    inwin = (g["close_utc"] >= cutoff).to_numpy()
    cand = np.flatnonzero(inwin & np.isfinite(z) & (z >= z_min) & np.isfinite(m) & (m >= min_mentions))
    kept: list[int] = []
    for pos in cand:
        if not kept or pos - kept[-1] > merge_bars:
            kept.append(int(pos))
    return np.asarray(kept, dtype=int)


def _boot_mean_ci(vals: np.ndarray, n_boot: int, rng: np.random.Generator) -> tuple[float, float, float]:
    v = vals[np.isfinite(vals)]
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(v.mean())
    if v.size < 2:
        return mean, float("nan"), float("nan")
    means = rng.choice(v, size=(n_boot, v.size), replace=True).mean(axis=1)
    return mean, float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _side_stats(cum: np.ndarray, n_boot: int, rng: np.random.Generator) -> dict:
    cols = [_boot_mean_ci(cum[:, j], n_boot, rng) if len(cum) else (float("nan"),) * 3 for j in range(len(HORIZONS))]
    return {
        "mean": [c[0] for c in cols], "lo": [c[1] for c in cols], "hi": [c[2] for c in cols],
        "n": int(len(cum)),
        "n_by_h": [int(np.isfinite(cum[:, j]).sum()) if len(cum) else 0 for j in range(len(HORIZONS))],
    }


def event_verdict(bull: dict, bear: dict, baseline: Sequence[float], horizon: int = EXAMPLE_HORIZON, n_open: int = 0) -> str:
    n_bull, n_bear = bull["n"], bear["n"]
    total = n_bull + n_bear
    if total == 0:
        return (f"No buzz spike met the rule (mention z-score of at least {Z_MIN:g} with at least {MIN_MENTIONS} posts in the bar) "
                "in this window, so there is nothing to study here.")
    j = HORIZONS.index(horizon)
    base = baseline[j]

    def side(label: str, s: dict) -> tuple[str, bool]:
        mean, lo, hi, n = s["mean"][j], s["lo"][j], s["hi"][j], s["n"]
        if n == 0 or not math.isfinite(mean):
            return f"there were no {label} spikes", False
        txt = f"{label} spikes ({n}) average {_sg(mean * 100)}%"
        differs = False
        if math.isfinite(lo) and math.isfinite(hi):
            txt += f" (95% interval {_sg(lo * 100)}% to {_sg(hi * 100)}%)"
            differs = bool(math.isfinite(base) and (base < lo or base > hi))
        return txt, differs

    t_bull, d_bull = side("bullish", bull)
    t_bear, d_bear = side("bearish", bear)
    base_txt = f"{_sg(base * 100)}%" if math.isfinite(base) else "n/a"
    head = f"{_bars(horizon)} after the spike, {t_bull} and {t_bear}, against {base_txt} for an average bar. "
    if d_bull and d_bear:
        tail = "Both differ from the baseline, which is unusual for a sample this small."
    elif d_bull:
        tail = "Only the bullish case differs from the baseline."
    elif d_bear:
        tail = "Only the bearish case differs from the baseline."
    else:
        tail = "Neither interval excludes the baseline, so there is no reliable drift after a buzz spike."
    if total < 10:
        tail += f" With {total} event{'s' if total != 1 else ''} in all, treat this as an anecdote, not evidence."
    if n_open * 2 >= total:
        who = ("The only spike sits" if total == 1 else f"All {total} spikes sit" if n_open == total
               else f"{n_open} of the {total} spikes sit")
        tail += f" {who} on the first bar of the session, where posts made overnight pile up, so part of that buzz is a backlog rather than fresh news."
    return head + tail


def event_study(feat: pd.DataFrame, exchange: str, cutoff: pd.Timestamp, tz: str = "UTC",
                n_boot: int = N_BOOT_EVENTS, seed: int = 0) -> dict:
    """Event-study result for one exchange (the ``events.json`` entry). Returns are log returns (decimal)."""
    d = feat[feat["exchange"] == exchange].sort_values(["symbol", "close_utc"])
    rng = np.random.default_rng(seed)
    base_rows: list[np.ndarray] = []
    ev_rows: list[dict] = []
    for sym, g in d.groupby("symbol", sort=True):
        g = g.reset_index(drop=True)
        fwd = forward_log_returns(g["c"].to_numpy(dtype=float))
        day = g["close_utc"].dt.tz_convert(tz).dt.date.to_numpy()
        first_bar = np.r_[True, day[1:] != day[:-1]]
        inwin = (g["close_utc"] >= cutoff).to_numpy()
        base_rows.append(fwd[inwin])
        for pos in detect_events(g, cutoff):
            r = g.iloc[pos]
            ev_rows.append({
                "symbol": str(sym), "close_utc": r["close_utc"], "mentions": float(r["mentions"]),
                "mention_z": float(r["mention_z"]), "sent": float(r["sent_bar"]) if pd.notna(r.get("sent_bar")) else float("nan"),
                "cum": fwd[pos], "first_bar": bool(first_bar[pos]),
            })
    base_all = np.vstack(base_rows) if base_rows else np.empty((0, len(HORIZONS)))
    baseline = [float(np.nanmean(base_all[:, j])) if np.isfinite(base_all[:, j]).any() else float("nan") for j in range(len(HORIZONS))]
    cum = np.vstack([e["cum"] for e in ev_rows]) if ev_rows else np.empty((0, len(HORIZONS)))
    sent = np.array([e["sent"] for e in ev_rows], dtype=float)
    bull = _side_stats(cum[sent > 0], n_boot, rng)
    bear = _side_stats(cum[sent < 0], n_boot, rng)
    j6 = HORIZONS.index(EXAMPLE_HORIZON)
    examples = []
    for e in sorted(ev_rows, key=lambda e: (-e["mention_z"], -e["mentions"], e["symbol"]))[:MAX_EXAMPLES]:
        ret = float(e["cum"][j6])
        examples.append({
            "symbol": e["symbol"],
            "time_local": pd.Timestamp(e["close_utc"]).tz_convert(tz).strftime("%a %d %b %H:%M"),
            "mentions": int(e["mentions"]), "sent": e["sent"],
            "ret_6h_pct": ret * 100 if math.isfinite(ret) else float("nan"),
            "mention_z": e["mention_z"],
        })
    n_open = int(sum(e["first_bar"] for e in ev_rows))
    return {
        "h": list(HORIZONS), "bull": bull, "bear": bear, "baseline": baseline,
        "n_events": int(len(ev_rows)), "n_open_bar": n_open,
        "verdict": event_verdict(bull, bear, baseline, n_open=n_open),
        "examples": examples,
    }


# ---------------------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------------------
def jsonable(obj: Any) -> Any:
    """Plain python for ``json.dumps``: numpy scalars unwrapped, NaN / inf turned into None."""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj
