"""UTC alignment and trading-session helpers.

Rule used everywhere: a record with timestamp ``ts`` belongs to the first bar whose
close is strictly later than ``ts``. Records made during lunch, after the close or on
a weekend therefore roll forward into the next session's first bar, and nothing is
ever attached to a bar whose close price was already known.
"""
from __future__ import annotations

from datetime import datetime, time

import numpy as np
import pandas as pd


def to_utc(value, source_tz: str) -> pd.Timestamp:
    """Parse epoch seconds, ISO strings (with or without offset) or local strings to UTC."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return pd.NaT
    if isinstance(value, (int, np.integer)) or (isinstance(value, float)):
        return pd.Timestamp(int(value), unit="s", tz="UTC")
    if isinstance(value, str):
        s = value.strip()
        if s.isdigit():
            return pd.Timestamp(int(s), unit="s", tz="UTC")
        for fmt in ("%Y.%m.%d %H:%M", "%Y.%m.%d %H:%M:%S", "%y.%m.%d %H:%M"):
            try:
                ts = pd.Timestamp(datetime.strptime(s, fmt))
                return ts.tz_localize(source_tz).tz_convert("UTC")
            except ValueError:
                pass
        ts = pd.Timestamp(s)
    else:
        ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        ts = ts.tz_localize(source_tz)
    return ts.tz_convert("UTC")


def _t(s: str) -> time:
    h, m = s.split(":")
    return time(int(h), int(m))


def bar_close_local(start_local: pd.Timestamp, sessions: list[tuple[str, str]], minutes: int = 60) -> pd.Timestamp:
    """Close of a bar that starts at ``start_local``, clipped to the end of its session."""
    end = start_local + pd.Timedelta(minutes=minutes)
    for s_open, s_close in sessions:
        o, c = _t(s_open), _t(s_close)
        if o <= start_local.time() < c:
            sess_end = start_local.normalize() + pd.Timedelta(hours=c.hour, minutes=c.minute)
            return min(end, sess_end)
    return end


def assign_bar(ts_utc: pd.Series, bar_closes: pd.Series | np.ndarray) -> pd.Series:
    """Map each timestamp to the close (UTC) of the first bar that closes strictly after it.

    Timestamps after the last known close map to NaT (they belong to a bar not yet formed).
    """
    closes = pd.DatetimeIndex(pd.Series(bar_closes).dropna().sort_values().unique())
    ts = pd.DatetimeIndex(pd.to_datetime(ts_utc, utc=True))
    idx = closes.searchsorted(ts, side="right")
    out = np.full(len(ts), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    ok = idx < len(closes)
    out[ok] = closes.tz_convert("UTC").tz_localize(None).values[idx[ok]]
    res = pd.Series(pd.to_datetime(out).tz_localize("UTC"), index=getattr(ts_utc, "index", None))
    res[~ok] = pd.NaT
    return res
