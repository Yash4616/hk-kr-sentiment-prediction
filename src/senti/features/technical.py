"""Bar-level technical features. Every value at row t uses only rows <= t of the same symbol."""
from __future__ import annotations

import numpy as np
import pandas as pd

TECH_COLS = [
    "ret_1", "ret_3", "ret_6", "rsi_14", "atr_14", "atr_pct", "vol_z", "hl_range_pct", "bar_of_day",
]

_EXCHANGE_TZ = {
    "HK": "Asia/Hong_Kong", "HKEX": "Asia/Hong_Kong",
    "KR": "Asia/Seoul", "KRX": "Asia/Seoul", "KOSPI": "Asia/Seoul",
}


def _wilder(x: pd.Series, n: int) -> pd.Series:
    """Wilder smoothing (alpha = 1/n); NaN until n observations are available."""
    return x.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def _true_range(h: pd.Series, l: pd.Series, c: pd.Series) -> pd.Series:
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1, skipna=True)
    return tr


def _rsi(c: pd.Series, n: int = 14) -> pd.Series:
    d = c.diff()
    up = _wilder(d.clip(lower=0.0), n)
    dn = _wilder((-d).clip(lower=0.0), n)
    tot = up + dn
    rsi = 100.0 * up / tot
    return rsi.where(tot > 0, np.where(up.notna(), 50.0, np.nan))


def _bar_of_day(g: pd.DataFrame) -> pd.Series:
    """0-based position of each bar within its local trading day."""
    tz = _EXCHANGE_TZ.get(str(g["exchange"].iloc[0]).upper(), "UTC") if "exchange" in g else "UTC"
    ref = g["open_utc"] if "open_utc" in g else g["close_utc"] - pd.Timedelta(nanoseconds=1)
    day = pd.DatetimeIndex(pd.to_datetime(ref, utc=True)).tz_convert(tz).date
    return g.groupby(day).cumcount()


def _one(g: pd.DataFrame) -> pd.DataFrame:
    c, h, l, v = g["c"].astype(float), g["h"].astype(float), g["l"].astype(float), g["v"].astype(float)
    lc = np.log(c)
    g = g.copy()
    for k in (1, 3, 6):
        g[f"ret_{k}"] = lc.diff(k)
    g["rsi_14"] = _rsi(c, 14)
    g["atr_14"] = _wilder(_true_range(h, l, c), 14)
    g["atr_pct"] = g["atr_14"] / c
    roll = v.rolling(20, min_periods=20)
    sd = roll.std()
    z = (v - roll.mean()) / sd
    g["vol_z"] = z.where(sd > 0, np.where(sd.notna(), 0.0, np.nan))
    g["hl_range_pct"] = (h - l) / c
    g["bar_of_day"] = _bar_of_day(g).to_numpy()
    return g


def add_technicals(bars: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``bars`` (sorted by symbol, close_utc) with technical columns added."""
    if bars.empty:
        out = bars.copy()
        for col in TECH_COLS:
            out[col] = pd.Series(dtype=float)
        return out
    srt = bars.sort_values(["symbol", "close_utc"], kind="stable")
    parts = [_one(g) for _, g in srt.groupby("symbol", sort=False)]
    return pd.concat(parts).reset_index(drop=True)


def daily_atr(bars_1d: pd.DataFrame, n: int = 14) -> float:
    """Latest Wilder ATR (price units) for one symbol's daily bars; NaN if fewer than n bars."""
    if bars_1d is None or len(bars_1d) < n:
        return float("nan")
    d = bars_1d.sort_values("close_utc")
    atr = _wilder(_true_range(d["h"].astype(float), d["l"].astype(float), d["c"].astype(float)), n)
    last = atr.iloc[-1]
    return float(last) if np.isfinite(last) else float("nan")
