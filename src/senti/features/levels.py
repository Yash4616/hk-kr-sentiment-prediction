"""Support / resistance confluence engine.

Five independent generators (pivot, swing, volume, round, crowd) produce weighted candidate
prices. Candidates within 0.5 x daily ATR are merged; a merged level is stronger the more
distinct sources and the more weight it collects.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from senti.features.technical import daily_atr

SOURCES = ("pivot", "swing", "volume", "round", "crowd")
Candidate = tuple[float, float, str]  # (price, weight, source)
_W_REF = 3.0  # total weight at which the weight term of the strength saturates


@dataclass
class Level:
    price: float
    strength: float
    sources: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"price": round(float(self.price), 6), "strength": round(float(self.strength), 4),
                "sources": [str(s) for s in self.sources]}


@dataclass
class Levels:
    supports: list[Level] = field(default_factory=list)
    resistances: list[Level] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"supports": [x.to_dict() for x in self.supports],
                "resistances": [x.to_dict() for x in self.resistances]}


def pivot_points(h: float, l: float, c: float) -> dict:
    """Classic floor pivots from one session's high, low and close."""
    p = (h + l + c) / 3.0
    return {"P": p, "R1": 2 * p - l, "S1": 2 * p - h, "R2": p + (h - l), "S2": p - (h - l)}


# --- generators -------------------------------------------------------------------------

def _pivot_candidates(bars_1d: pd.DataFrame) -> list[Candidate]:
    if bars_1d.empty:
        return []
    last = bars_1d.sort_values("close_utc").iloc[-1]
    pv = pivot_points(float(last["h"]), float(last["l"]), float(last["c"]))
    w = {"P": 1.0, "R1": 0.8, "S1": 0.8, "R2": 0.5, "S2": 0.5}
    return [(pv[k], w[k], "pivot") for k in pv if np.isfinite(pv[k]) and pv[k] > 0]


def _fractals(x: pd.Series, high: bool) -> np.ndarray:
    """Boolean mask of 5-bar fractal highs (or lows): extreme vs. two bars each side."""
    if high:
        left = pd.concat([x.shift(1), x.shift(2)], axis=1).max(axis=1, skipna=False)
        right = pd.concat([x.shift(-1), x.shift(-2)], axis=1).max(axis=1, skipna=False)
        return ((x > left) & (x >= right)).to_numpy()
    left = pd.concat([x.shift(1), x.shift(2)], axis=1).min(axis=1, skipna=False)
    right = pd.concat([x.shift(-1), x.shift(-2)], axis=1).min(axis=1, skipna=False)
    return ((x < left) & (x <= right)).to_numpy()


def _swing_candidates(bars: pd.DataFrame, tol: float, scale: float, half_life: float) -> list[Candidate]:
    if len(bars) < 5:
        return []
    d = bars.sort_values("close_utc")
    n = len(d)
    out: list[Candidate] = []
    for col, high in (("h", True), ("l", False)):
        x = d[col].astype(float).reset_index(drop=True)
        vals = x.to_numpy()
        idx = np.flatnonzero(_fractals(x, high))
        if idx.size == 0:
            continue
        touches = (np.abs(vals[None, :] - vals[idx][:, None]) <= tol).sum(axis=1)
        age = (n - 1) - idx
        recency = 0.25 + 0.75 * np.exp(-age / half_life)
        w = scale * np.sqrt(np.minimum(touches, 6)) * recency
        out += [(float(vals[i]), float(wi), "swing") for i, wi in zip(idx, w)]
    return out


def _volume_candidates(bars_60m: pd.DataFrame, n_bins: int = 40, top: int = 6) -> list[Candidate]:
    if bars_60m.empty:
        return []
    tp = ((bars_60m["h"] + bars_60m["l"] + bars_60m["c"]) / 3.0).to_numpy(float)
    v = bars_60m["v"].to_numpy(float)
    ok = np.isfinite(tp) & np.isfinite(v) & (v > 0)
    tp, v = tp[ok], v[ok]
    if tp.size == 0 or tp.max() <= tp.min():
        return []
    vol, edges = np.histogram(tp, bins=n_bins, weights=v)
    pad = np.concatenate([[0.0], vol, [0.0]])
    peak = (vol > pad[:-2]) & (vol >= pad[2:]) & (vol > 0)
    idx = np.flatnonzero(peak)
    idx = idx[np.argsort(-vol[idx])][:top]
    centres = (edges[:-1] + edges[1:]) / 2.0
    return [(float(centres[i]), float(0.8 * vol[i] / vol.max()), "volume") for i in idx]


def _round_step(price: float) -> float:
    """1/2/5 x 10^k step closest (in log terms) to price / 40."""
    target = price / 40.0
    k = math.floor(math.log10(target))
    cands = np.array([m * 10.0 ** e for e in (k, k + 1) for m in (1, 2, 5)])
    return float(cands[np.argmin(np.abs(np.log(cands / target)))])


def _round_candidates(price: float) -> list[Candidate]:
    if not price > 0:
        return []
    step = _round_step(price)
    below = math.ceil(price / step - 1e-9) - 1
    above = math.floor(price / step + 1e-9) + 1
    ks = [below, below - 1, above, above + 1]
    return [(round(k * step, 10), 0.5, "round") for k in ks if k * step > 0]


def _crowd_candidates(crowd: list[tuple[float, float]] | None, price: float, tol: float) -> list[Candidate]:
    if not crowd or not price > 0:
        return []
    arr = np.array([(p, w) for p, w in crowd if p and w and w > 0], dtype=float).reshape(-1, 2)
    if arr.size == 0:
        return []
    arr = arr[np.abs(arr[:, 0] / price - 1.0) <= 0.15]
    out: list[Candidate] = []
    for members in _group(arr[:, 0], tol):
        p, w = arr[members, 0], arr[members, 1]
        total = float(w.sum())
        out.append((float(np.average(p, weights=w)), min(1.0, math.log1p(total) / math.log1p(10.0)), "crowd"))
    return out


# --- clustering and scoring -----------------------------------------------------------------

def _group(prices: np.ndarray, tol: float) -> list[np.ndarray]:
    """Index groups over ``prices`` where each group spans at most ``tol`` (greedy, ascending)."""
    order = np.argsort(prices, kind="stable")
    sp = prices[order]
    groups, i = [], 0
    while i < len(sp):
        j = int(np.searchsorted(sp, sp[i] + tol, side="right"))
        groups.append(order[i:j])
        i = j
    return groups


def cluster_candidates(cands: list[Candidate], tol: float) -> list[Level]:
    """Merge candidates within ``tol`` into levels scored by confluence of sources and weight."""
    if not cands:
        return []
    price = np.array([c[0] for c in cands], dtype=float)
    weight = np.array([c[1] for c in cands], dtype=float)
    src = np.array([c[2] for c in cands], dtype=object)
    levels = []
    for m in _group(price, tol):
        w = weight[m]
        total = float(w.sum())
        mean = float(np.average(price[m], weights=w)) if total > 0 else float(price[m].mean())
        names = sorted({str(s) for s in src[m]})
        conf = 0.6 * (len(names) / len(SOURCES)) + 0.4 * min(1.0, total / _W_REF)
        levels.append(Level(price=mean, strength=float(min(1.0, conf)), sources=names))
    return levels


def _pad(side: list[Level], price: float, atr: float, n: int, sign: int) -> list[Level]:
    """Fill up to ``n`` levels with price -/+ k x ATR (k = 1, 2, ...), skipping spots already covered."""
    out = list(side)
    k = 1
    while len(out) < n:
        p = max(price + sign * k * atr, price * 0.01)
        k += 1
        if any(abs(x.price - p) < 0.5 * atr for x in out) and k < 50:
            continue
        out.append(Level(price=p, strength=0.1, sources=["atr"]))
    return sorted(out, key=lambda x: abs(x.price - price))[:n]


def compute_levels(
    bars_1d: pd.DataFrame,
    bars_60m: pd.DataFrame,
    price: float,
    crowd_prices: list[tuple[float, float]] | None = None,
    n_each: int = 2,
) -> Levels:
    """Nearest ``n_each`` supports below and resistances above ``price`` for one symbol."""
    if not bars_1d.empty:
        bars_1d = bars_1d.sort_values("close_utc")
    if not bars_60m.empty:
        bars_60m = bars_60m.sort_values("close_utc")
    atr = daily_atr(bars_1d)
    if not np.isfinite(atr) or atr <= 0:
        atr = 0.01 * price
    tol = 0.5 * atr
    touch_tol = 0.25 * atr

    cands: list[Candidate] = []
    cands += _pivot_candidates(bars_1d)
    cands += _swing_candidates(bars_1d.tail(60), touch_tol, 1.0, 30.0)
    cands += _swing_candidates(bars_60m.tail(480), touch_tol, 0.5, 120.0)
    cands += _volume_candidates(bars_60m)
    cands += _round_candidates(price)
    cands += _crowd_candidates(crowd_prices, price, tol)

    levels = cluster_candidates(cands, tol)
    sup = sorted((x for x in levels if x.price < price), key=lambda x: -x.price)[:n_each]
    res = sorted((x for x in levels if x.price > price), key=lambda x: x.price)[:n_each]
    return Levels(supports=_pad(sup, price, atr, n_each, -1), resistances=_pad(res, price, atr, n_each, +1))
