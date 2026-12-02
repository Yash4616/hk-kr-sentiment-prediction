import numpy as np
import pandas as pd

from senti.features.technical import add_technicals, daily_atr

HK_CLOSES = ["10:30", "11:30", "12:00", "14:00", "15:00", "16:00"]  # local bar closes


def make_bars(symbol: str = "0700", days: int = 12, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2026-03-02", periods=days)
    closes = [
        pd.Timestamp(f"{d.date()} {t}", tz="Asia/Hong_Kong").tz_convert("UTC")
        for d in dates for t in HK_CLOSES
    ]
    n = len(closes)
    c = 400 * np.exp(np.cumsum(rng.normal(0, 0.004, n)))
    o = np.concatenate([[c[0]], c[:-1]])
    h = np.maximum(o, c) * (1 + rng.uniform(0, 0.003, n))
    l = np.minimum(o, c) * (1 - rng.uniform(0, 0.003, n))
    v = rng.lognormal(10, 0.5, n)
    close = pd.DatetimeIndex(closes)
    return pd.DataFrame({
        "symbol": symbol, "exchange": "HK", "interval": "60m",
        "open_utc": close - pd.Timedelta(minutes=60), "close_utc": close,
        "o": o, "h": h, "l": l, "c": c, "v": v,
    })


def test_rsi_bounded():
    out = add_technicals(make_bars())
    rsi = out["rsi_14"].dropna()
    assert len(rsi) > 0
    assert rsi.between(0, 100).all()


def test_ret_1_hand_calculation():
    bars = make_bars()
    out = add_technicals(bars)
    c = bars["c"].to_numpy()
    assert np.isnan(out["ret_1"].iloc[0])
    assert np.isclose(out["ret_1"].iloc[5], np.log(c[5] / c[4]))
    assert np.isclose(out["ret_3"].iloc[5], np.log(c[5] / c[2]))
    assert np.isclose(out["ret_6"].iloc[9], np.log(c[9] / c[3]))


def test_no_lookahead():
    bars = make_bars()
    base = add_technicals(bars)
    changed = bars.copy()
    changed.loc[changed.index[-1], ["o", "h", "l", "c", "v"]] = [900.0, 1000.0, 10.0, 950.0, 1e9]
    alt = add_technicals(changed)
    cols = ["ret_1", "ret_3", "ret_6", "rsi_14", "atr_14", "atr_pct", "vol_z", "hl_range_pct", "bar_of_day"]
    pd.testing.assert_frame_equal(base.loc[: len(base) - 2, cols], alt.loc[: len(alt) - 2, cols])
    assert not np.isclose(base["rsi_14"].iloc[-1], alt["rsi_14"].iloc[-1])


def test_vol_z_finite_after_warmup():
    out = add_technicals(make_bars(days=12))
    assert out["vol_z"].iloc[:19].isna().all()
    assert np.isfinite(out["vol_z"].iloc[19:]).all()


def test_atr_range_and_bar_of_day():
    out = add_technicals(make_bars(days=6))
    assert (out["atr_14"].dropna() > 0).all()
    assert np.allclose(out["atr_pct"].dropna(), (out["atr_14"] / out["c"]).dropna())
    assert np.allclose(out["hl_range_pct"], (out["h"] - out["l"]) / out["c"])
    assert out["bar_of_day"].tolist() == [0, 1, 2, 3, 4, 5] * 6


def test_multiple_symbols_independent():
    a, b = make_bars("0700", seed=1), make_bars("9988", seed=2)
    both = add_technicals(pd.concat([a, b], ignore_index=True))
    solo = add_technicals(b)
    got = both[both["symbol"] == "9988"].reset_index(drop=True)
    pd.testing.assert_series_equal(got["rsi_14"], solo["rsi_14"])
    assert np.isnan(both.loc[both["symbol"] == "9988", "ret_1"].iloc[0])


def test_daily_atr():
    few = make_bars(days=5).iloc[::6].reset_index(drop=True)
    assert len(few) == 5 and np.isnan(daily_atr(few))
    d = make_bars(days=30).iloc[::6].reset_index(drop=True)
    atr = daily_atr(d)
    assert np.isfinite(atr) and atr > 0
    assert np.isclose(atr, add_technicals(d)["atr_14"].iloc[-1])
