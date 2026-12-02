import pandas as pd

from senti.config import ConfigError, load_settings
from senti.timeutils import assign_bar, bar_close_local, to_utc

HK_SESS = [("09:30", "12:00"), ("13:00", "16:00")]


def test_settings_has_two_exchanges_five_tickers_each():
    s = load_settings()
    assert set(s.exchanges) == {"HK", "KR"}
    for ex in s.exchanges.values():
        assert len(ex.tickers) == 5
        assert len(ex.sources) >= 2


def test_missing_token_raises_clear_error(tmp_path, monkeypatch):
    monkeypatch.delenv("APIFY_TOKEN", raising=False)
    monkeypatch.delenv("EXA_API_KEY", raising=False)
    s = load_settings(env_file=tmp_path / "none.env")
    s.apify_token = None
    try:
        s.require_keys()
        raise AssertionError("expected ConfigError")
    except ConfigError as e:
        assert ".env" in str(e)


def test_naver_kst_naive_to_utc():
    assert to_utc("2026-11-30T10:15:00", "Asia/Seoul") == pd.Timestamp("2026-11-30 01:15", tz="UTC")


def test_daum_dotted_format_to_utc():
    assert to_utc("2026.12.02 16:11", "Asia/Seoul") == pd.Timestamp("2026-12-02 07:11", tz="UTC")


def test_epoch_and_offset_strings():
    assert to_utc(0, "Asia/Hong_Kong") == pd.Timestamp("1970-01-01", tz="UTC")
    assert to_utc("2026-12-02T08:27:08+00:00", "Asia/Hong_Kong") == pd.Timestamp("2026-12-02 08:27:08", tz="UTC")


def test_hk_lunch_bar_clipped_to_noon():
    start = pd.Timestamp("2026-12-01 11:30", tz="Asia/Hong_Kong")
    assert bar_close_local(start, HK_SESS) == pd.Timestamp("2026-12-01 12:00", tz="Asia/Hong_Kong")


def _closes():
    local = ["2026-11-27 15:00", "2026-11-27 16:00", "2026-11-30 10:30", "2026-11-30 12:00", "2026-11-30 14:00"]
    return pd.Series([pd.Timestamp(x, tz="Asia/Hong_Kong").tz_convert("UTC") for x in local])


def test_lunch_break_post_rolls_to_1400_bar():
    ts = pd.Series([pd.Timestamp("2026-11-30 12:30", tz="Asia/Hong_Kong").tz_convert("UTC")])
    assert assign_bar(ts, _closes()).iloc[0] == pd.Timestamp("2026-11-30 14:00", tz="Asia/Hong_Kong")


def test_weekend_post_rolls_to_monday_first_bar():
    ts = pd.Series([pd.Timestamp("2026-11-29 20:00", tz="Asia/Hong_Kong").tz_convert("UTC")])
    assert assign_bar(ts, _closes()).iloc[0] == pd.Timestamp("2026-11-30 10:30", tz="Asia/Hong_Kong")


def test_post_exactly_at_close_goes_to_next_bar():
    ts = pd.Series([pd.Timestamp("2026-11-27 16:00", tz="Asia/Hong_Kong").tz_convert("UTC")])
    assert assign_bar(ts, _closes()).iloc[0] == pd.Timestamp("2026-11-30 10:30", tz="Asia/Hong_Kong")


def test_post_after_last_close_is_unassigned():
    ts = pd.Series([pd.Timestamp("2026-11-30 15:00", tz="Asia/Hong_Kong").tz_convert("UTC")])
    assert pd.isna(assign_bar(ts, _closes()).iloc[0])
