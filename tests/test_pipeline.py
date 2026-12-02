import numpy as np
import pandas as pd

from senti import pipeline


def test_live_log_round_trip_and_check(tmp_path, monkeypatch):
    """A forecast logged by _log_live is scored by check() once the next bar exists (no dtype crash)."""
    monkeypatch.setattr(pipeline, "LIVE_FILE", tmp_path / "live.csv")
    snap = pd.DataFrame([{"exchange": "HK", "symbol": "0700", "price": 100.0, "pred_price": 101.0, "pred_ret_pct": 1.0,
                          "p_up": 0.6, "price_time_utc": pd.Timestamp("2026-12-02T08:00Z")}])
    latest = pd.DataFrame({"symbol": ["0700"]}).set_index("symbol")
    pipeline._log_live(snap, latest, pd.Timestamp("2026-12-02T09:00Z"))
    bars = pd.DataFrame({"symbol": ["0700", "0700"], "close_utc": pd.to_datetime(["2026-12-02T08:00Z", "2026-12-03T02:30Z"], utc=True),
                         "c": [100.0, 102.0]})
    monkeypatch.setattr(pipeline, "fetch_bars", lambda *a, **k: bars)
    live = pipeline.check(None)
    row = live.iloc[0]
    assert row["actual_price"] == 102.0 and row["dir_hit"] == 1.0 and abs(row["abs_err"] - 1.0) < 1e-9
    assert row["target_close_utc"].startswith("2026-12-03T02:30")
    # a second run must not crash on the now-filled string column
    pipeline._log_live(snap.assign(price_time_utc=pd.Timestamp("2026-12-03T02:30Z")), latest, pd.Timestamp("2026-12-03T03:00Z"))
    assert len(pd.read_csv(pipeline.LIVE_FILE)) == 2


def test_date_only_news_moved_to_end_of_day():
    news = pd.DataFrame({
        "ts_utc": pd.to_datetime(["2026-12-01T00:00:00Z", "2026-12-01T03:15:00Z"], utc=True),
        "title": ["騰訊早盤跌超3%", "Tencent shares fall"], "text": ["", ""],
    })
    out = pipeline._fix_news(news)
    assert out["date_only"].tolist() == [True, False]
    assert out["ts_utc"].iloc[0] == pd.Timestamp("2026-12-01T23:59:59Z")
    assert out["ts_utc"].iloc[1] == pd.Timestamp("2026-12-01T03:15:00Z")
    assert out["lang"].tolist() == ["zh", "en"]


def test_current_price_uses_latest_close():
    d1 = pd.DataFrame({"close_utc": pd.to_datetime(["2026-11-30T08:00Z", "2026-12-01T08:00Z"], utc=True), "c": [10.0, 11.0]})
    h1 = pd.DataFrame({"close_utc": pd.to_datetime(["2026-12-02T03:30Z"], utc=True), "c": [12.0]})
    price, ts, prev = pipeline._current_price(d1, h1)
    assert price == 12.0 and ts == pd.Timestamp("2026-12-02T03:30Z") and prev == 11.0
    price, ts, prev = pipeline._current_price(d1, h1.iloc[:0])
    assert price == 11.0 and prev == 10.0 and not np.isnan(prev)
