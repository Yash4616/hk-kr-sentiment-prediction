"""Per-ticker extras: multi-signal direction vote, level touch probabilities, holder sentiment."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import norm

# (name, threshold): a signal votes +1 above +threshold, -1 below -threshold, 0 in between
VOTE_SIGNALS = (
    ("Social mood", 0.05),
    ("Mood trend, 24h", 0.05),
    ("News tone", 0.05),
    ("Crowd buy/sell intent", 0.10),
    ("Next-hour model", 0.0005),
    ("Next-session model", 0.002),
    ("Price trend, 5 sessions", 0.005),
)


def _sign(x, thr: float) -> int | None:
    if x is None or not math.isfinite(float(x)):
        return None
    return 1 if x > thr else -1 if x < -thr else 0


def direction_vote(values: dict[str, float]) -> tuple[str, list[dict], str]:
    """Each available signal votes bullish / neutral / bearish. Direction needs a net margin of 2 votes
    and at least 40% of the available signals; otherwise it is Neutral."""
    votes = []
    for name, thr in VOTE_SIGNALS:
        v = _sign(values.get(name), thr)
        if v is not None:
            votes.append({"signal": name, "vote": v, "value": float(values[name])})
    n = len(votes)
    net = sum(v["vote"] for v in votes)
    bull, bear = sum(v["vote"] > 0 for v in votes), sum(v["vote"] < 0 for v in votes)
    if n and net >= 2 and bull / n >= 0.4:
        label = "Bullish"
    elif n and net <= -2 and bear / n >= 0.4:
        label = "Bearish"
    else:
        label = "Neutral"
    detail = f"{bull} bullish, {bear} bearish, {n - bull - bear} neutral of {n} signals"
    return label, votes, detail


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
