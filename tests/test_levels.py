import json

import numpy as np
import pandas as pd

from senti.features.levels import Level, Levels, cluster_candidates, compute_levels, pivot_points
from senti.features.technical import daily_atr


def _bars(n: int, freq: str, seed: int, start: float = 100.0, vol: float = 0.012) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = pd.date_range("2026-01-05 08:00", periods=n, freq=freq, tz="UTC")
    c = start * np.exp(np.cumsum(rng.normal(0, vol, n)))
    o = np.concatenate([[c[0]], c[:-1]])
    h = np.maximum(o, c) * (1 + rng.uniform(0, 0.008, n))
    l = np.minimum(o, c) * (1 - rng.uniform(0, 0.008, n))
    v = rng.lognormal(10, 0.6, n)
    return pd.DataFrame({
        "symbol": "0700", "exchange": "HK", "interval": "x",
        "open_utc": close - pd.Timedelta(hours=1), "close_utc": close,
        "o": o, "h": h, "l": l, "c": c, "v": v,
    })


def daily(n: int = 60, seed: int = 1) -> pd.DataFrame:
    return _bars(n, "D", seed)


def hourly(n: int = 300, seed: int = 2) -> pd.DataFrame:
    return _bars(n, "h", seed, vol=0.004)


def test_pivots_known_values():
    p = pivot_points(110, 90, 100)
    assert p == {"P": 100.0, "R1": 110.0, "S1": 90.0, "R2": 120.0, "S2": 80.0}


def test_supports_below_resistances_above_price():
    d, h = daily(), hourly()
    price = float(d["c"].iloc[-1])
    lv = compute_levels(d, h, price)
    assert len(lv.supports) == 2 and len(lv.resistances) == 2
    assert all(x.price < price for x in lv.supports)
    assert all(x.price > price for x in lv.resistances)
    assert [x.price for x in lv.supports] == sorted((x.price for x in lv.supports), reverse=True)
    assert [x.price for x in lv.resistances] == sorted(x.price for x in lv.resistances)
    for x in lv.supports + lv.resistances:
        assert 0.0 < x.strength <= 1.0 and x.sources


def test_crowd_price_becomes_support():
    d, h = daily(), hourly()
    price = float(d["c"].iloc[-1])
    crowd = price * 0.95
    base = compute_levels(d, h, price, n_each=6)
    lv = compute_levels(d, h, price, crowd_prices=[(crowd, 80.0), (crowd * 1.001, 40.0)], n_each=6)
    hit = [x for x in lv.supports if "crowd" in x.sources]
    assert hit and abs(hit[0].price - crowd) < 0.5 * daily_atr(d)
    assert all(x.price < price for x in lv.supports)
    assert not any("crowd" in x.sources for x in base.supports + base.resistances)


def test_crowd_filtered_outside_15pct():
    d, h = daily(), hourly()
    price = float(d["c"].iloc[-1])
    lv = compute_levels(d, h, price, crowd_prices=[(price * 0.7, 500.0), (price * 1.3, 500.0)], n_each=8)
    assert not any("crowd" in x.sources for x in lv.supports + lv.resistances)


def test_close_candidates_merge():
    atr = 2.0
    cands = [(95.0, 1.0, "pivot"), (95.0 + 0.1 * atr, 1.0, "crowd"), (99.0, 1.0, "round")]
    out = cluster_candidates(cands, 0.5 * atr)
    assert len(out) == 2
    assert out[0].sources == ["crowd", "pivot"]
    assert np.isclose(out[0].price, 95.1)
    assert out[1].sources == ["round"]
    assert out[0].strength > out[1].strength


def test_end_to_end_merge_with_pivot():
    d, h = daily(), hourly()
    last = d.iloc[-1]
    s1 = pivot_points(last["h"], last["l"], last["c"])["S1"]
    atr = daily_atr(d)
    lv = compute_levels(d, h, s1 + 3 * atr, crowd_prices=[(s1 + 0.1 * atr, 50.0)], n_each=6)
    merged = [x for x in lv.supports if {"pivot", "crowd"} <= set(x.sources)]
    assert merged and len(merged[0].sources) >= 2


def test_padding_with_few_bars():
    d, h = daily(4), hourly(5)
    price = 100.0
    lv = compute_levels(d, h, price, n_each=10)
    assert len(lv.supports) == 10 and len(lv.resistances) == 10
    assert all(x.price < price for x in lv.supports) and all(x.price > price for x in lv.resistances)
    padded = [x for x in lv.supports + lv.resistances if x.sources == ["atr"]]
    assert padded and all(x.strength == 0.1 for x in padded)
    dist = [price - x.price for x in lv.supports]
    assert dist == sorted(dist)


def test_padding_uses_one_percent_when_atr_missing():
    price = 100.0
    lv = compute_levels(daily(4).iloc[0:0], hourly(5).iloc[0:0], price, n_each=10)
    sup = {round(x.price, 6): x for x in lv.supports}
    res = {round(x.price, 6): x for x in lv.resistances}
    assert sup[99.0].sources == ["atr"] and res[101.0].sources == ["atr"]
    assert sup[99.0].strength == 0.1


def test_to_dict_json_safe():
    d, h = daily(), hourly()
    price = float(d["c"].iloc[-1])
    lv = compute_levels(d, h, price, crowd_prices=[(price * 0.97, 30.0)])
    out = json.loads(json.dumps(lv.to_dict()))
    assert set(out) == {"supports", "resistances"}
    assert set(out["supports"][0]) == {"price", "strength", "sources"}
    assert isinstance(Levels([Level(1.0, 0.5, ["a"])], []).to_dict()["supports"][0]["sources"], list)
