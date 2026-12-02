import logging
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from senti.config import load_settings
from senti.ingest import prices
from senti.ingest.prices import COLUMNS, fetch_bars, latest_price
from senti.timeutils import bar_close_local

HK_DAY = "2026-12-01"
HK_STARTS = ["09:30", "10:30", "11:30", "12:30", "13:30", "14:30", "15:30"]
KR_STARTS = ["09:00", "10:00", "11:00", "12:00", "13:00", "14:00"]


@pytest.fixture(scope="module")
def settings():
    return load_settings()


def _frame(times: list[str], tz: str, base: float = 100.0) -> pd.DataFrame:
    idx = pd.DatetimeIndex(pd.to_datetime(times)).tz_localize(tz)
    c = base + np.arange(len(idx), dtype=float)
    return pd.DataFrame(
        {"Open": c - 0.5, "High": c + 1, "Low": c - 1, "Close": c, "Adj Close": c, "Volume": 1000.0 + np.arange(len(idx)),
         "Dividends": 0.0, "Stock Splits": 0.0},
        index=idx,
    )


def _fake_history():
    """Stand-in for the yfinance call: HK and KR symbols get their own session grids."""

    def hist(yf_symbol: str, interval: str, lookback_days: int) -> pd.DataFrame:
        hk = yf_symbol.endswith(".HK")
        tz = "Asia/Hong_Kong" if hk else "Asia/Seoul"
        if interval == "1d":
            return _frame(["2026-11-30", "2026-12-01"], tz)
        starts = HK_STARTS if hk else KR_STARTS
        return _frame([f"{HK_DAY} {s}" for s in starts], tz)

    return hist


def test_hk_1130_bar_close_clipped_to_session_end(settings):
    start = pd.Timestamp(f"{HK_DAY} 11:30", tz="Asia/Hong_Kong")
    close = bar_close_local(start, settings.exchanges["HK"].sessions)
    assert close == pd.Timestamp(f"{HK_DAY} 12:00", tz="Asia/Hong_Kong")
    assert close.tz_convert("UTC") == pd.Timestamp(f"{HK_DAY} 04:00", tz="UTC")


def test_fetch_bars_clips_hk_1130_and_kr_last_bar(settings, monkeypatch):
    monkeypatch.setattr(prices, "_history", _fake_history())
    bars = fetch_bars(settings, "60m", 10, now_utc=pd.Timestamp("2026-12-02", tz="UTC"))
    hk = bars[bars.symbol == "0700"].copy()
    hk["start"] = hk.open_utc.dt.tz_convert("Asia/Hong_Kong").dt.strftime("%H:%M")
    hk = hk.set_index("start")
    assert hk.loc["11:30", "close_utc"] == pd.Timestamp(f"{HK_DAY} 04:00", tz="UTC")
    assert hk.loc["12:30", "close_utc"] == pd.Timestamp(f"{HK_DAY} 05:30", tz="UTC")  # Yahoo's 12:30 bar ends 13:30 HKT
    assert hk.loc["15:30", "close_utc"] == pd.Timestamp(f"{HK_DAY} 08:00", tz="UTC")  # clipped to the 16:00 close
    kr = bars[bars.symbol == "005930"]
    assert kr.close_utc.iloc[0] == pd.Timestamp(f"{HK_DAY} 01:00", tz="UTC")  # 09:00-10:00 KST


def test_partial_last_bar_is_dropped(settings, monkeypatch):
    monkeypatch.setattr(prices, "_history", _fake_history())
    now = pd.Timestamp(f"{HK_DAY} 06:45", tz="UTC")  # 14:45 HKT, 15:45 KST
    bars = fetch_bars(settings, "60m", 10, now_utc=now)
    assert (bars.close_utc <= now).all()
    hk = bars[bars.symbol == "0700"]
    assert len(hk) == 5  # the 14:30 bar closes 15:30 HKT and the 15:30 bar closes 16:00 HKT
    assert hk.close_utc.iloc[-1] == pd.Timestamp(f"{HK_DAY} 06:30", tz="UTC")
    assert len(bars[bars.symbol == "005930"]) == 6  # KR bars all closed (last one at 15:00 KST = 06:00 UTC)


def test_bar_closing_exactly_now_is_kept(settings, monkeypatch):
    monkeypatch.setattr(prices, "_history", _fake_history())
    bars = fetch_bars(settings, "60m", 10, now_utc=pd.Timestamp(f"{HK_DAY} 04:00", tz="UTC"))
    hk = bars[bars.symbol == "0700"]
    assert hk.close_utc.iloc[-1] == pd.Timestamp(f"{HK_DAY} 04:00", tz="UTC")


def test_nan_close_rows_are_dropped(settings, monkeypatch):
    def hist(yf_symbol, interval, lookback_days):
        df = _fake_history()(yf_symbol, interval, lookback_days)
        df.iloc[2, df.columns.get_loc("Close")] = np.nan
        return df

    monkeypatch.setattr(prices, "_history", hist)
    bars = fetch_bars(settings, "60m", 10, now_utc=pd.Timestamp("2026-12-02", tz="UTC"))
    assert bars.c.notna().all()
    assert len(bars[bars.symbol == "0700"]) == len(HK_STARTS) - 1


def test_hk_and_kr_bars_are_utc_and_monotonic(settings, monkeypatch):
    monkeypatch.setattr(prices, "_history", _fake_history())
    bars = fetch_bars(settings, "60m", 10, now_utc=pd.Timestamp("2026-12-02", tz="UTC"))
    assert list(bars.columns) == COLUMNS
    assert bars.symbol.nunique() == 10 and set(bars.exchange) == {"HK", "KR"}
    for col in ("open_utc", "close_utc"):
        assert str(bars[col].dtype) == "datetime64[ns, UTC]"
    assert (bars.close_utc > bars.open_utc).all()
    assert bars.groupby("symbol").close_utc.apply(lambda s: s.is_monotonic_increasing and s.is_unique).all()
    assert bars.symbol.is_monotonic_increasing
    assert all(bars[c].dtype == float for c in ("o", "h", "l", "c", "v"))


def test_daily_bars_span_first_open_to_last_close(settings, monkeypatch):
    monkeypatch.setattr(prices, "_history", _fake_history())
    bars = fetch_bars(settings, "1d", 10, now_utc=pd.Timestamp("2026-12-05", tz="UTC"))
    hk = bars[bars.symbol == "0700"].iloc[-1]
    assert (hk.open_utc, hk.close_utc) == (pd.Timestamp(f"{HK_DAY} 01:30", tz="UTC"), pd.Timestamp(f"{HK_DAY} 08:00", tz="UTC"))
    kr = bars[bars.symbol == "005930"].iloc[-1]
    assert (kr.open_utc, kr.close_utc) == (pd.Timestamp(f"{HK_DAY} 00:00", tz="UTC"), pd.Timestamp(f"{HK_DAY} 06:30", tz="UTC"))
    # today's daily bar is partial until the session closes
    early = fetch_bars(settings, "1d", 10, now_utc=pd.Timestamp(f"{HK_DAY} 05:00", tz="UTC"))
    assert early[early.symbol == "0700"].close_utc.iloc[-1] == pd.Timestamp("2026-11-30 08:00", tz="UTC")


def test_empty_and_failing_tickers_are_skipped_and_logged(settings, monkeypatch, caplog):
    def hist(yf_symbol, interval, lookback_days):
        if yf_symbol == "9988.HK":
            return pd.DataFrame()
        if yf_symbol == "3690.HK":
            raise RuntimeError("boom")
        return _fake_history()(yf_symbol, interval, lookback_days)

    monkeypatch.setattr(prices, "_history", hist)
    with caplog.at_level(logging.WARNING, logger="senti.ingest.prices"):
        bars = fetch_bars(settings, "60m", 10, now_utc=pd.Timestamp("2026-12-02", tz="UTC"))
    assert {"9988", "3690"}.isdisjoint(set(bars.symbol)) and bars.symbol.nunique() == 8
    assert "9988.HK" in caplog.text and "3690.HK" in caplog.text


def test_bad_interval_rejected(settings):
    with pytest.raises(ValueError):
        fetch_bars(settings, "5m", 5)


def test_latest_price_is_last_close(settings, monkeypatch):
    monkeypatch.setattr(prices, "_history", _fake_history())
    bars = fetch_bars(settings, "60m", 10, now_utc=pd.Timestamp("2026-12-02", tz="UTC"))
    assert latest_price(bars, "0700") == 106.0
    assert latest_price(bars, "005930") == 105.0
    with pytest.raises(KeyError):
        latest_price(bars, "9999")


@pytest.mark.live
def test_live_60m_bars_for_0700(settings):
    hk = settings.exchanges["HK"]
    only = replace(hk, tickers=[t for t in hk.tickers if t.yf == "0700.HK"])
    s = replace(settings, exchanges={"HK": only})
    now = pd.Timestamp.now(tz="UTC")
    bars = fetch_bars(s, "60m", 10, now_utc=now)
    assert not bars.empty and set(bars.symbol) == {"0700"}
    assert str(bars.close_utc.dtype) == "datetime64[ns, UTC]"
    assert bars.close_utc.is_monotonic_increasing and (bars.close_utc <= now).all()
    assert ((bars.close_utc - bars.open_utc) <= pd.Timedelta(minutes=60)).all()
    assert (bars.close_utc > bars.open_utc).all()
    assert latest_price(bars, "0700") > 0
