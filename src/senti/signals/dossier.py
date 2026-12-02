"""Per-ticker extras: multi-signal direction vote, level touch probabilities, holder sentiment."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import norm

# (name, threshold, group): a signal votes +1 above +threshold, -1 below -threshold, 0 in between.
# Signals built from the same posts share a group and together cast ONE vote (their majority), so
# three readings of the same chatter cannot outvote news and price on their own.
VOTE_SIGNALS = (
    ("Social mood", 0.05, "social posts"),
    ("Mood trend, 24h", 0.05, "social posts"),
    ("Crowd buy/sell intent", 0.10, "social posts"),
    ("News tone", 0.05, "news"),
    ("Next-hour model", 0.0005, "next-hour model"),
    ("Next-session model", 0.002, "next-session model"),
    ("Price trend, 5 sessions", 0.005, "price trend"),
)


def _sign(x, thr: float) -> int | None:
    if x is None:
        return None
    x = float(x)
    if not math.isfinite(x):
        return None
    return 1 if x > thr else -1 if x < -thr else 0


def direction_vote(values: dict[str, float], excluded: dict[str, str] | None = None) -> tuple[str, list[dict], str]:
    """Each available signal votes bullish / neutral / bearish; signals of one group are folded into a
    single group vote. Direction needs a net margin of 2 group votes and at least 40% of the counted
    groups; otherwise it is Neutral. Signals in ``excluded`` (name -> reason, e.g. a model with no
    validated edge) are listed but not counted."""
    excluded = excluded or {}
    votes, groups = [], {}
    for name, thr, group in VOTE_SIGNALS:
        v = _sign(values.get(name), thr)
        if v is None:
            continue
        counted = name not in excluded
        votes.append({"signal": name, "vote": v, "value": float(values[name]), "group": group, "counted": counted,
                      **({"reason": excluded[name]} if not counted else {})})
        if counted:
            groups.setdefault(group, []).append(v)
    gv = {g: int(np.sign(sum(vs))) for g, vs in groups.items()}
    n = len(gv)
    net = sum(gv.values())
    bull, bear = sum(v > 0 for v in gv.values()), sum(v < 0 for v in gv.values())
    if n and net >= 2 and bull / n >= 0.4:
        label = "Bullish"
    elif n and net <= -2 and bear / n >= 0.4:
        label = "Bearish"
    else:
        label = "Neutral"
    detail = f"{bull} bullish, {bear} bearish, {n - bull - bear} neutral of {n} independent signal groups"
    skipped = sorted({v["signal"] for v in votes if not v["counted"]})
    if skipped:
        detail += f" ({', '.join(skipped).lower()} not counted: no validated edge)"
    return label, votes, detail


def backtest_vote(daily_frame: pd.DataFrame, bars_1d: pd.DataFrame) -> dict:
    """Walk the scraped window day by day and score the vote's call for the next session.

    Only signals that can be rebuilt causally for past days take part: social mood (3-day
    mention-weighted sentiment up to the close), news tone (24h before the close) and the 5-session
    price trend. A day's call is a hit when the next close moves in the called direction; neutral
    calls and zero moves are not scored. The binomial p-value uses one observation per trading day."""
    from scipy.stats import binomtest

    f = daily_frame.dropna(subset=["y"]).copy()
    if f.empty:
        return {"n_calls": 0, "n_rows": 0, "hit_rate": float("nan"), "p": float("nan")}
    b = bars_1d.sort_values(["symbol", "close_utc"]).copy()
    b["ret5"] = b.groupby("symbol")["c"].transform(lambda c: np.log(c / c.shift(5)))
    f = f.merge(b[["symbol", "close_utc", "ret5"]], on=["symbol", "close_utc"], how="left")
    calls = []
    for r in f.itertuples(index=False):
        label, _, _ = direction_vote({"Social mood": r.sent_ew_3d,
                                      "News tone": r.news_sent, "Price trend, 5 sessions": r.ret5})
        calls.append({"Bullish": 1, "Bearish": -1}.get(label, 0))
    f["call"] = calls
    scored = f[(f["call"] != 0) & (f["y"] != 0)]
    if scored.empty:
        return {"n_calls": 0, "n_rows": int(len(f)), "hit_rate": float("nan"), "p": float("nan"),
                "note": "the vote made no directional call on any past day of the window"}
    hit = (np.sign(scored["y"]) == scored["call"]).astype(float)
    per_day = hit.groupby(scored["close_utc"].to_numpy()).mean()
    n_eff = int(len(per_day))
    k_eff = int(round(per_day.mean() * n_eff))
    return {"n_calls": int(len(scored)), "n_rows": int(len(f)), "n_days": n_eff, "hit_rate": float(hit.mean()),
            "p": float(binomtest(k_eff, n_eff, 0.5, alternative="greater").pvalue),
            "signals": ["Social mood", "News tone", "Price trend, 5 sessions"]}


def daily_sigma(bars_1d: pd.DataFrame, n: int = 20) -> float:
    """Std of daily log returns over the last ``n`` sessions."""
    c = bars_1d.sort_values("close_utc")["c"].to_numpy(dtype=float)
    r = np.diff(np.log(c))[-n:]
    return float(np.std(r, ddof=1)) if len(r) >= 5 else float("nan")


def touch_probability(price: float, level: float, sigma: float, horizon_days: float = 1.0) -> float:
    """P(price touches ``level`` within the horizon), driftless random walk with the reflection principle:
    2 * (1 - Phi(|ln(level/price)| / (sigma * sqrt(h))))."""
    if not (price > 0 and level > 0 and sigma > 0 and math.isfinite(sigma)):
        return float("nan")
    z = abs(math.log(level / price)) / (sigma * math.sqrt(horizon_days))
    return float(min(1.0, 2 * (1 - norm.cdf(z))))


def add_touch_probabilities(levels: list[dict], price: float, sigma: float) -> list[dict]:
    return [{**lv, "p_touch_1d": touch_probability(price, lv["price"], sigma),
             "p_touch_5d": touch_probability(price, lv["price"], sigma, 5)} for lv in levels]
