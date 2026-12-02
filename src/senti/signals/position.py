"""Suggested position from the n+1 forecast, sentiment and support/resistance levels."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class Position:
    side: str            # Long / Short / Flat
    size_pct: float      # % of capital, capped at 10
    entry: float
    stop: float
    target: float
    rr: float
    rationale: str

    def to_dict(self) -> dict:
        return asdict(self)


def suggest_position(price: float, pred_ret: float, p_up: float, sent: float, supports: list[dict], resistances: list[dict],
                     atr: float, cost_bps: float = 20.0, min_rr: float = 1.5, max_size: float = 10.0) -> Position:
    """Long when the forecast clears costs, the direction model agrees and social mood does not
    disagree; Short is the mirror image; otherwise Flat. Stop beyond the nearest opposite level,
    target at the nearest level in the trade's direction, skipped if reward/risk < ``min_rr``."""
    nan = float("nan")
    cost = cost_bps / 1e4
    atr = atr if atr and atr > 0 else price * 0.01
    s1 = supports[0]["price"] if supports else price - atr
    r1 = resistances[0]["price"] if resistances else price + atr
    edge = abs(pred_ret) - cost

    side = "Flat"
    if pred_ret > cost and p_up >= 0.55 and sent > -0.05:
        side = "Long"
    elif pred_ret < -cost and p_up <= 0.45 and sent < 0.05:
        side = "Short"

    if side == "Flat":
        why = (f"Forecast {pred_ret * 100:+.2f}% vs {cost * 100:.2f}% cost, P(up) {p_up:.0%}, sentiment {sent:+.2f}: "
               "no edge after costs or signals disagree.")
        return Position("Flat", 0.0, nan, nan, nan, nan, why)

    if side == "Long":
        stop = s1 - 0.25 * atr
        target = r1 if r1 > price else price + atr
        if len(resistances) > 1 and (target - price) < 1.5 * (price - stop):
            target = resistances[1]["price"]
    else:
        stop = r1 + 0.25 * atr
        target = s1 if s1 < price else price - atr
        if len(supports) > 1 and (price - target) < 1.5 * (stop - price):
            target = supports[1]["price"]
    risk, reward = abs(price - stop), abs(target - price)
    rr = reward / risk if risk > 0 else 0.0
    if rr < min_rr:
        return Position("Flat", 0.0, nan, nan, nan, round(rr, 2),
                        f"{side} signal (forecast {pred_ret * 100:+.2f}%, P(up) {p_up:.0%}) but reward/risk {rr:.2f} < {min_rr}: skip.")
    conf = abs(p_up - 0.5) * 2                     # 0..1
    size = float(np.clip(max_size * (0.4 * conf + 0.6 * min(1.0, edge / (2 * cost))), 1.0, max_size))
    why = (f"Forecast {pred_ret * 100:+.2f}% (cost {cost * 100:.2f}%), P(up) {p_up:.0%}, sentiment {sent:+.2f}; "
           f"stop beyond {'S1' if side == 'Long' else 'R1'}, target next level, R:R {rr:.1f}.")
    return Position(side, round(size, 1), price, round(stop, 4), round(target, 4), round(rr, 2), why)
