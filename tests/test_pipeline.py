import numpy as np
import pandas as pd

from senti import pipeline


def test_live_log_round_trip_and_check(tmp_path, monkeypatch):
    """A forecast logged by _log_live is scored by check() once the next bar exists (no dtype crash)."""
    monkeypatch.setattr(pipeline, "LIVE_FILE", tmp_path / "live.csv")
    snap = pd.DataFrame([{"exchange": "HK", "symbol": "0700", "price": 100.5, "pred_price": 101.0, "pred_ret_pct": 1.0,
                          "p_up": 0.6, "pred_base_price": 100.0, "pred_base_time_utc": pd.Timestamp("2026-12-02T08:00Z")}])
    latest = pd.DataFrame({"symbol": ["0700"]}).set_index("symbol")
    pipeline._log_live(snap, latest, pd.Timestamp("2026-12-02T09:00Z"))
    bars = pd.DataFrame({"symbol": ["0700", "0700"], "close_utc": pd.to_datetime(["2026-12-02T08:00Z", "2026-12-03T02:30Z"], utc=True),
                         "c": [100.0, 102.0]})
    monkeypatch.setattr(pipeline, "fetch_bars", lambda *a, **k: bars)
    live = pipeline.check(None)
    row = live.iloc[0]
    # the base is the bar the model forecast from (100.0), not the later displayed price (100.5)
    assert row["last_price"] == 100.0 and row["actual_price"] == 102.0 and row["dir_hit"] == 1.0
    assert abs(row["abs_err"] - 1.0) < 1e-9 and row["target_close_utc"].startswith("2026-12-03T02:30")
    # a second run must not crash on the now-filled string column
    pipeline._log_live(snap.assign(pred_base_time_utc=pd.Timestamp("2026-12-03T02:30Z")), latest, pd.Timestamp("2026-12-03T03:00Z"))
    assert len(pd.read_csv(pipeline.LIVE_FILE)) == 2


def test_live_log_rerun_on_same_base_keeps_latest_forecast_and_zero_move_is_unscored(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "LIVE_FILE", tmp_path / "live.csv")
    latest = pd.DataFrame({"symbol": ["0700"]}).set_index("symbol")
    base = {"exchange": "HK", "symbol": "0700", "price": 100.0, "p_up": 0.6, "pred_base_price": 100.0,
            "pred_base_time_utc": pd.Timestamp("2026-12-02T08:00Z")}
    pipeline._log_live(pd.DataFrame([{**base, "pred_price": 99.0, "pred_ret_pct": -1.0}]), latest, pd.Timestamp("2026-12-02T08:30Z"))
    pipeline._log_live(pd.DataFrame([{**base, "pred_price": 101.0, "pred_ret_pct": 1.0}]), latest, pd.Timestamp("2026-12-02T09:00Z"))
    log_ = pd.read_csv(pipeline.LIVE_FILE)
    assert len(log_) == 1 and log_["pred_price"].iloc[0] == 101.0
    bars = pd.DataFrame({"symbol": ["0700"], "close_utc": pd.to_datetime(["2026-12-03T02:30Z"], utc=True), "c": [100.0]})
    monkeypatch.setattr(pipeline, "fetch_bars", lambda *a, **k: bars)
    live = pipeline.check(None)
    assert live["actual_price"].iloc[0] == 100.0 and np.isnan(live["dir_hit"].iloc[0])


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


def test_blind_normalizer_flags_insiders():
    from senti.ingest.normalize import normalize_blind
    items = [
        {"post_id": "a", "symbol": "005930", "company": "삼성전자", "title": "성과급", "text": "올해 분위기 좋다",
         "ts": "2026-11-30T03:00:00.000Z", "likes": 5, "comments": 2, "affiliation": "삼성전자", "url": "u"},
        {"post_id": "b", "symbol": "005930", "company": "삼성전자", "title": "삼전", "text": "주식 물렸다",
         "ts": "2026-11-30T04:00:00.000Z", "likes": 1, "comments": 0, "affiliation": "NC", "url": "u"},
    ]
    df = normalize_blind(items)
    assert df["context"].tolist() == ["insider", ""]
    assert str(df["ts_utc"].dt.tz) == "UTC" and df["ticker"].tolist() == ["005930", "005930"]


def test_telegram_exchange_from_item():
    from senti.ingest.normalize import normalize_telegram
    items = [{"post_id": "c/1", "ts": "2026-11-30T03:00:00+00:00", "text": "삼성전자 상승", "views": 10, "reactions": 0,
              "channel": "c", "exchange": "KR", "subscribers": 1000, "url": "u"},
             {"post_id": "d/1", "ts": "2026-11-30T03:00:00+00:00", "text": "腾讯", "views": 10, "reactions": 0,
              "channel": "d", "subscribers": 1000, "url": "u"}]
    assert normalize_telegram(items)["exchange"].tolist() == ["KR", "HK"]


def test_moomoo_normalizer_ticker_from_feed_unless_shared():
    from senti.ingest.normalize import normalize_moomoo
    items = [
        {"kind": "post", "symbol": "0700", "post_id": "1", "ts": 1796190102, "text": "騰訊回購", "likes": 3, "comments": 1, "views": "50"},
        {"kind": "reply", "symbol": "0700", "post_id": "1/9", "parent_id": "1", "ts": 1796195206, "text": "跟", "likes": 0},
        # an index post carried by two stock feeds: ticker left to text matching
        {"kind": "post", "symbol": "0700", "post_id": "2", "ts": 1796190000, "text": "恒指收跌", "likes": 0},
        {"kind": "post", "symbol": "9988", "post_id": "2", "ts": 1796190000, "text": "恒指收跌", "likes": 0},
    ]
    df = normalize_moomoo(items)
    assert df["post_id"].tolist() == ["1", "1/9", "2"]
    assert df["ticker"].tolist()[:2] == ["0700", "0700"] and df["ticker"].isna().tolist()[2]
    assert df["context"].tolist() == ["", "reply", ""]
    assert df["ts_utc"].iloc[0] == pd.Timestamp("2026-12-02T05:41:42Z") and df["views"].iloc[0] == 50.0
