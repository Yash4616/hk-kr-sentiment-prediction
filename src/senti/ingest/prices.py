"""Price bars (60m and 1d) from Yahoo Finance, normalised to UTC.

Yahoo labels each intraday bar with its *start* time in exchange-local time. The bar
close is derived from the exchange sessions in the settings, so a bar that straddles a
session end (e.g. the HK 11:30 bar) closes at the session end, not an hour later.
Bars that have not closed yet at ``now_utc`` are dropped, which keeps every later join
free of look-ahead.
"""
from __future__ import annotations

import logging

import pandas as pd
import yfinance as yf

from ..config import Exchange, Settings, Ticker
from ..timeutils import bar_close_local

log = logging.getLogger(__name__)

COLUMNS = ["symbol", "exchange", "interval", "open_utc", "close_utc", "o", "h", "l", "c", "v"]
INTERVALS = ("60m", "1d")
ATTEMPTS = 2


def _history(yf_symbol: str, interval: str, lookback_days: int) -> pd.DataFrame:
    """Raw Yahoo history with a tz-aware index and Open/High/Low/Close/Volume columns."""
    return yf.Ticker(yf_symbol).history(
        period=f"{lookback_days}d", interval=interval, auto_adjust=False, prepost=False
    )


def _empty() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in COLUMNS})


def _utc_ns(values) -> pd.DatetimeIndex:
    return pd.to_datetime(values, utc=True).astype("datetime64[ns, UTC]")


def _to_bars(raw: pd.DataFrame | None, ticker: Ticker, exchange: Exchange, interval: str) -> pd.DataFrame:
    """Convert one ticker's raw Yahoo frame into the bar schema (all bars, none dropped)."""
    if raw is None or raw.empty:
        return _empty()
    raw = raw[~raw.index.duplicated(keep="last")]
    idx = pd.DatetimeIndex(raw.index)
    idx = idx.tz_localize(exchange.tz) if idx.tz is None else idx.tz_convert(exchange.tz)

    if interval == "60m":
        starts = list(idx)
        closes = [bar_close_local(s, exchange.sessions) for s in starts]
    else:  # daily rows are labelled with the local trade date at 00:00
        day = idx.tz_localize(None).normalize()
        first_open = pd.Timedelta(f"{exchange.sessions[0][0]}:00")
        last_close = pd.Timedelta(f"{exchange.sessions[-1][1]}:00")
        starts = list((day + first_open).tz_localize(exchange.tz))
        closes = list((day + last_close).tz_localize(exchange.tz))

    out = pd.DataFrame(
        {
            "symbol": ticker.symbol,
            "exchange": exchange.code,
            "interval": interval,
            "open_utc": _utc_ns(starts),
            "close_utc": _utc_ns(closes),
            "o": raw["Open"].astype(float).to_numpy(),
            "h": raw["High"].astype(float).to_numpy(),
            "l": raw["Low"].astype(float).to_numpy(),
            "c": raw["Close"].astype(float).to_numpy(),
            "v": raw["Volume"].astype(float).to_numpy(),
        }
    )
    return out


def fetch_bars(
    settings: Settings, interval: str, lookback_days: int, now_utc: pd.Timestamp | None = None
) -> pd.DataFrame:
    """Closed bars for every configured ticker, sorted by symbol then close time (UTC)."""
    if interval not in INTERVALS:
        raise ValueError(f"interval must be one of {INTERVALS}, got {interval!r}")
    now = pd.Timestamp.now(tz="UTC") if now_utc is None else pd.Timestamp(now_utc)
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")

    # Yahoo's period is counted back from today: when rebuilding an older as_of, reach back further so
    # the same lookback before as_of is still covered (rows after as_of are cut below)
    lag_days = max(0, (pd.Timestamp.now(tz="UTC") - now).days)
    if lag_days:
        lookback_days += lag_days
        if interval == "60m" and lookback_days > 729:
            log.warning("as_of is %d days old: Yahoo keeps only ~730 days of 60m bars", lag_days)
    frames: list[pd.DataFrame] = []
    for exchange in settings.exchanges.values():
        for ticker in exchange.tickers:
            bars = _empty()
            for attempt in range(1, ATTEMPTS + 1):
                try:
                    bars = _to_bars(_history(ticker.yf, interval, lookback_days), ticker, exchange, interval)
                except Exception:
                    log.exception("yfinance %s %s failed (attempt %d)", ticker.yf, interval, attempt)
                    continue
                if not bars.empty:
                    break
            if bars.empty:
                log.warning("no %s bars returned for %s", interval, ticker.yf)
                continue
            frames.append(bars)

    if not frames:
        return _empty()
    out = pd.concat(frames, ignore_index=True)
    n_all = len(out)
    out = out[out["c"].notna() & (out["close_utc"] <= now)]
    if len(out) < n_all:
        log.info("dropped %d partial or empty %s bars", n_all - len(out), interval)
    return out.sort_values(["symbol", "close_utc"]).reset_index(drop=True)[COLUMNS]


def latest_price(bars: pd.DataFrame, symbol: str) -> float:
    """Last close for ``symbol`` (the bar with the latest close time)."""
    rows = bars[bars["symbol"] == symbol]
    if rows.empty:
        raise KeyError(f"no bars for {symbol}")
    return float(rows.sort_values("close_utc", kind="stable")["c"].iloc[-1])
