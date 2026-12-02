"""Secondary forecast: the next trading day's close (daily n+1).

Target: y = ln(C[d+1] / C[d]) where C is the official daily close of the same stock and d+1 is its
next trading day (a Friday row targets Monday). The predicted price is C[d] * exp(y_hat).

The validation mirrors the hourly model (``senti.model.train``): expanding window over trading days,
a model predicting at day t only trains on rows whose target had been realised before t (1-day
embargo), baselines next to every learned model, a Diebold-Mariano test against the random walk
and a permutation test that shuffles the sentiment features.

Every post is assigned to the first daily close strictly after it, so day d only sees information
published before day d's close. A post made after today's close counts for tomorrow.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from senti.features.aggregate import engagement_weight
from senti.features.technical import add_technicals
from senti.model.train import dm_test, metrics, ridge, walk_forward_splits
from senti.timeutils import assign_bar

log = logging.getLogger(__name__)

PRICE_FEATS_1D = ["ret_1", "ret_3", "rsi_14", "atr_pct", "vol_z"]
SENT_FEATS_1D = ["mentions", "mention_z", "sent_ew", "sent_ew_3d", "bull_ratio", "news_sent"]
FEATURE_SETS_1D = {"ridge_price": PRICE_FEATS_1D, "ridge_all": PRICE_FEATS_1D + SENT_FEATS_1D}
LEARNED_1D = tuple(FEATURE_SETS_1D)
MODELS_1D = ("random_walk",) + LEARNED_1D

BULL_THRESHOLD = 0.1          # sentiment above +0.1 counts as bullish, below -0.1 as bearish
MENTION_Z_MIN_DAYS = 3        # days of in-window history before the buzz z-score is non-zero
SENT_ROLL_DAYS = 3            # trading days in the mention-weighted sentiment average
NEWS_LOOKBACK = pd.Timedelta(hours=24)
BPS2 = 1e8                    # squared log-return -> squared basis points

_AGG_COLS = ["mentions", "w_sum", "ws_sum", "pos", "neg"]


def _utc(ts) -> pd.Timestamp:
    ts = pd.Timestamp(ts)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _rows_for(df: pd.DataFrame | None, col: str, symbol: str) -> pd.DataFrame | None:
    if df is None or df.empty or col not in df.columns:
        return None
    return df[df[col] == symbol]


# ---------------------------------------------------------------- features
def _social_daily(closes: pd.DatetimeIndex, posts: pd.DataFrame | None, window_start: pd.Timestamp) -> pd.DataFrame:
    """Social features for ONE symbol, one row per daily close (positional, RangeIndex)."""
    agg = pd.DataFrame(0.0, index=closes, columns=_AGG_COLS)
    if posts is not None and not posts.empty:
        keep = ~posts["is_spam"].fillna(False).astype(bool) & ~posts["is_dup"].fillna(False).astype(bool)
        p = posts[keep & posts["sent"].notna()].reset_index(drop=True)
        if not p.empty:
            p["bar_close"] = assign_bar(p["ts_utc"], closes).array
            p = p.dropna(subset=["bar_close"])           # after the last close: belongs to a day not yet formed
            p["w"] = engagement_weight(p)
            p["ws"] = p["w"] * p["sent"]
            p["pos"] = (p["sent"] > BULL_THRESHOLD).astype(float)
            p["neg"] = (p["sent"] < -BULL_THRESHOLD).astype(float)
            g = p.groupby("bar_close").agg(mentions=("sent", "size"), w_sum=("w", "sum"), ws_sum=("ws", "sum"),
                                           pos=("pos", "sum"), neg=("neg", "sum"))
            agg = g.astype(float).reindex(closes).fillna(0.0)
    f = pd.DataFrame(index=range(len(closes)))
    in_window = np.asarray(closes >= window_start)
    mentions = pd.Series(agg["mentions"].to_numpy(), index=f.index)
    ws = pd.Series(agg["ws_sum"].to_numpy(), index=f.index)
    w = pd.Series(agg["w_sum"].to_numpy(), index=f.index)
    pos, neg = agg["pos"].to_numpy(), agg["neg"].to_numpy()
    f["mentions"] = mentions
    f["sent_ew"] = (ws / w.where(w > 0)).fillna(0.0)
    f["bull_ratio"] = pd.Series(pos / np.where(pos + neg > 0, pos + neg, np.nan), index=f.index).fillna(0.5)
    # abnormal buzz: z-score of log mentions against the scraped window only, using days up to and including d
    lm = np.log1p(mentions).where(in_window)
    sd = lm.expanding(min_periods=MENTION_Z_MIN_DAYS).std().replace(0, np.nan)
    f["mention_z"] = ((lm - lm.expanding(min_periods=MENTION_Z_MIN_DAYS).mean()) / sd).fillna(0.0)
    # 3-trading-day mention-weighted sentiment; days before the scraped window carry no weight
    m_w = mentions.where(in_window, 0.0)
    num = (m_w * f["sent_ew"]).rolling(SENT_ROLL_DAYS, min_periods=1).sum()
    den = m_w.rolling(SENT_ROLL_DAYS, min_periods=1).sum()
    f["sent_ew_3d"] = (num / den.where(den > 0)).fillna(0.0)
    return f


def _news_daily(closes: pd.DatetimeIndex, news: pd.DataFrame | None) -> np.ndarray:
    """Mean sentiment of news published in [close - 24h, close): strictly before the close. 0.0 if none."""
    if news is None or news.empty:
        return np.zeros(len(closes))
    ts = pd.to_datetime(news["ts_utc"], utc=True).dt.as_unit("ns")
    sent = pd.to_numeric(news["sent"], errors="coerce")
    ok = (ts.notna() & sent.notna()).to_numpy()
    t_i = ts[ok].astype("int64").to_numpy()
    s = sent[ok].to_numpy(dtype=float)
    order = np.argsort(t_i, kind="stable")
    t_i, s = t_i[order], s[order]
    cum = np.concatenate([[0.0], np.cumsum(s)])
    c_i = closes.as_unit("ns").asi8
    lo = np.searchsorted(t_i, c_i - NEWS_LOOKBACK.value, side="left")
    hi = np.searchsorted(t_i, c_i, side="left")
    cnt = hi - lo
    return np.where(cnt > 0, (cum[hi] - cum[lo]) / np.maximum(cnt, 1), 0.0)


def build_daily_frame(bars_1d: pd.DataFrame, posts: pd.DataFrame, news: pd.DataFrame, exchanges: dict,
                      window_start: pd.Timestamp) -> pd.DataFrame:
    """One row per (symbol, trading day) with daily technicals, social and news features and the next-day target.

    Technicals use the full daily history (so ``rsi_14`` and ``vol_z`` have their warm-up), the social
    z-score uses only days from ``window_start`` on, and only those days are returned. The latest row of
    each symbol has no next close yet: its ``y`` is NaN (it is the row to forecast from).
    ``exchanges`` maps an exchange code to an object with ``sources``; when present, posts from other
    sources are ignored."""
    window_start = _utc(window_start)
    bars = add_technicals(bars_1d).drop(columns=["bar_of_day", "interval"], errors="ignore")
    parts = []
    for sym, b in bars.groupby("symbol", sort=True):
        b = b.sort_values("close_utc").reset_index(drop=True)
        closes = pd.DatetimeIndex(pd.to_datetime(b["close_utc"], utc=True)).as_unit("ns")
        p = _rows_for(posts, "ticker", sym)
        sources = getattr(exchanges.get(b["exchange"].iloc[0]), "sources", None) if exchanges else None
        if p is not None and sources:
            p = p[p["source"].isin(list(sources))]
        f = b.join(_social_daily(closes, p, window_start))
        f["news_sent"] = _news_daily(closes, _rows_for(news, "symbol", sym))
        f["next_close"] = f["c"].shift(-1)
        f["target_close_utc"] = f["close_utc"].shift(-1)
        f["y"] = np.log(f["next_close"] / f["c"])
        parts.append(f[np.asarray(closes >= window_start)])
    if not parts:
        return pd.DataFrame(columns=list(bars.columns) + SENT_FEATS_1D + ["next_close", "target_close_utc", "y"])
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values(["close_utc", "symbol"], kind="stable").reset_index(drop=True)


# ---------------------------------------------------------------- validation
def _design(d: pd.DataFrame, feats: list[str]) -> np.ndarray:
    """Feature matrix, missing/inf -> 0 as in the hourly model; mention counts on a log scale."""
    X = d[feats].astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    if "mentions" in X:
        X["mentions"] = np.log1p(X["mentions"].clip(lower=0))
    return X.to_numpy()


def _walk_forward(d: pd.DataFrame, splits: list, X: dict[str, np.ndarray]) -> pd.DataFrame:
    y = d["y"].to_numpy(dtype=float)
    preds = {m: np.full(len(d), np.nan) for m in MODELS_1D}
    for train, test in splits:
        preds["random_walk"][test] = 0.0
        for name in LEARNED_1D:
            preds[name][test] = ridge().fit(X[name][train], y[train]).predict(X[name][test])
    out = d[["exchange", "symbol", "close_utc", "target_close_utc", "c", "next_close", "y"]].copy()
    for name, v in preds.items():
        out[name] = v
    return out.dropna(subset=["random_walk"]).reset_index(drop=True)


def _permutation(d: pd.DataFrame, splits: list, X_all: np.ndarray, n_perm: int, seed: int) -> dict:
    """Shuffle the sentiment columns jointly across rows, re-run the ridge_all walk-forward, compare OOS MSE."""
    y = d["y"].to_numpy(dtype=float)
    feats = FEATURE_SETS_1D["ridge_all"]
    sent_idx = [feats.index(c) for c in SENT_FEATS_1D]
    rng = np.random.default_rng(seed)

    def mse(X: np.ndarray) -> float:
        err = np.concatenate([ridge().fit(X[tr], y[tr]).predict(X[te]) - y[te] for tr, te in splits])
        return float(np.mean(err ** 2) * BPS2)

    real = mse(X_all)
    null = []
    for _ in range(n_perm):
        Xp = X_all.copy()
        Xp[:, sent_idx] = X_all[rng.permutation(len(d))][:, sent_idx]
        null.append(mse(Xp))
    p_val = (1 + sum(v <= real for v in null)) / (1 + n_perm)
    return {"metric": "OOS MSE (bps^2), ridge_all; lower is better", "real": real, "null": null,
            "n_perm": int(n_perm), "p": float(p_val)}


_OOS_COLS = ["exchange", "symbol", "close_utc", "target_close_utc", "c", "next_close", "y"] + list(MODELS_1D)


def evaluate_daily(frame: pd.DataFrame, tz: str, min_train_days: int = 3, embargo: int = 1,
                   n_perm: int = 200, seed: int = 0) -> tuple[dict, pd.DataFrame]:
    """Walk-forward by trading day for one exchange's daily frame (see ``build_daily_frame``).

    Models: ``random_walk`` (0), ``ridge_price`` and ``ridge_all`` (the same RidgeCV pipeline as the
    hourly model). Returns (results, out-of-sample frame). ``tz`` is the exchange time zone, used to
    count trading days. Errors are in basis points of return."""
    d = frame.dropna(subset=["y"]).sort_values(["close_utc", "symbol"], kind="stable").reset_index(drop=True)
    splits = list(walk_forward_splits(d["close_utc"], d["target_close_utc"], min_train_days, embargo, min_rows=10)) if len(d) else []
    if not splits:
        res = {"n": 0, "n_days": 0, "unit": "bps of return", "models": {}, "best_model": None, "model": None,
               "mae": float("nan"), "rmse": float("nan"), "hit_rate": float("nan"), "dm_test": None, "permutation": None,
               "validated_edge": False,
               "note": f"Only {len(d)} rows have a realised next-day close, too few to run a walk-forward test, "
                       "so no daily accuracy can be reported."}
        return res, pd.DataFrame(columns=_OOS_COLS)

    X = {name: _design(d, fs) for name, fs in FEATURE_SETS_1D.items()}
    oos = _walk_forward(d, splits, X)
    y, t = oos["y"].to_numpy(), oos["close_utc"].to_numpy()
    models = {m: metrics(y, oos[m].to_numpy(), t) for m in MODELS_1D}
    best = min(models, key=lambda m: models[m]["rmse"])
    learned = min(LEARNED_1D, key=lambda m: models[m]["rmse"])
    n_days = int(oos["close_utc"].dt.tz_convert(tz).dt.date.nunique())
    n_times = int(oos["close_utc"].nunique())          # the DM test runs on one loss differential per trading day
    dm = (dm_test(y, oos[learned].to_numpy(), oos["random_walk"].to_numpy(), times=t) if n_times >= 2
          else {"stat": float("nan"), "p": float("nan")})
    res = {
        "n": int(len(oos)), "n_days": n_days, "unit": "bps of return",
        "models": models, "best_model": best, "model": learned,
        "mae": models[learned]["mae"], "rmse": models[learned]["rmse"], "hit_rate": models[learned]["hit_rate"],
        "dm_test": {"model": learned, "vs": "random_walk", "n_times": n_times, **dm},
        "permutation": _permutation(d, splits, X["ridge_all"], n_perm, seed) if n_perm else None,
        # positions / direction votes only use the daily model if it beat the random walk significantly
        "validated_edge": bool(models[learned]["rmse"] < models["random_walk"]["rmse"] and dm.get("stat", 0) < 0
                               and dm.get("p", 1) < 0.05),
        "note": (f"Only {len(oos)} next-day forecasts over {n_days} trading days are available out of sample, "
                 "so these error, hit-rate and significance figures are indicative and cannot establish a real edge."),
    }
    return res, oos


# ---------------------------------------------------------------- live forecast
def predict_next_day(frame: pd.DataFrame, model: str = "ridge_all") -> pd.DataFrame:
    """Fit on every row with a realised target and forecast the next close from each symbol's latest row."""
    if model not in MODELS_1D:
        raise ValueError(f"unknown daily model {model!r}; choose one of {MODELS_1D}")
    cols = ["symbol", "exchange", "close_utc", "c", "pred_ret", "pred_price"]
    d = frame.sort_values(["symbol", "close_utc"], kind="stable")
    latest = d.groupby("symbol", sort=True).tail(1)
    train = d.dropna(subset=["y"])
    if model != "random_walk" and len(train) < 2:
        log.warning("daily forecast: only %d rows with a realised target, falling back to a zero return", len(train))
    if model == "random_walk" or len(train) < 2:
        pred = np.zeros(len(latest))
    else:
        feats = FEATURE_SETS_1D[model]
        pred = ridge().fit(_design(train, feats), train["y"].to_numpy(dtype=float)).predict(_design(latest, feats))
    out = latest[["symbol", "exchange", "close_utc", "c"]].reset_index(drop=True)
    out["pred_ret"] = pred
    out["pred_price"] = out["c"] * np.exp(pred)
    return out[cols]
