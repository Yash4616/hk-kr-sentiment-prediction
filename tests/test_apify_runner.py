"""Apify runner bookkeeping: archive naming, failed-request visibility, gap detection. No network."""
import json
import logging
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from senti.config import load_settings
from senti.ingest import apify_runner as ar
from senti.ingest.apify_runner import SourceJob


@pytest.fixture
def raw(tmp_path, monkeypatch):
    monkeypatch.setattr(ar, "RAW", tmp_path)
    return tmp_path


def _items(tag, n=2):
    return [{"post_id": f"{tag}{i}", "text": f"문서 {tag} {i}"} for i in range(n)]


# ---------------------------------------------------------------- archive / load_raw
def test_archive_never_overwrites_and_load_raw_merges(raw):
    p1 = ar.archive("naver", "20261202T0905Z_backfill", _items("a"))
    before = p1.read_text(encoding="utf-8")
    p2 = ar.archive("naver", "20261202T0905Z_backfill", _items("b"))
    p3 = ar.archive("naver", "20261202T0905Z_backfill", _items("c"))
    assert [p.name for p in (p1, p2, p3)] == [
        "20261202T0905Z_backfill.jsonl", "20261202T0905Z_backfill_2.jsonl", "20261202T0905Z_backfill_3.jsonl"]
    assert p1.read_text(encoding="utf-8") == before            # the first file is untouched
    assert "문서" in before                                      # non-ASCII is written as is

    # a main run of the same base id is merged with all backfill files
    ar.archive("naver", "20261202T0905Z", _items("m"))
    ids = {i["post_id"] for i in ar.load_raw("naver")}
    assert ids == {"a0", "a1", "b0", "b1", "c0", "c1", "m0", "m1"}


def test_archive_plain_run_id_suffixes_match_load_raw_pattern(raw):
    paths = [ar.archive("telegram", "20261202T0905Z", _items(t)) for t in "xyz"]
    assert [p.name for p in paths] == ["20261202T0905Z.jsonl", "20261202T0905Z_2.jsonl", "20261202T0905Z_3.jsonl"]
    assert len(ar.load_raw("telegram")) == 6
    assert len(ar.load_raw("telegram", "20261202T0905Z")) == 6


def test_load_raw_picks_latest_base_run_only(raw):
    ar.archive("naver", "0000_smoke", _items("s"))
    ar.archive("naver", "20261201T0905Z", _items("old"))
    ar.archive("naver", "20261202T0905Z", _items("new1"))
    ar.archive("naver", "20261202T0905Z", _items("new2"))            # duplicate run id -> _2
    ar.archive("naver", "20261202T0905Z_backfill", _items("bf"))
    ar.archive("naver", "20261202T0905Z_backfill", _items("bf2"))    # -> _backfill_2
    got = {i["post_id"] for i in ar.load_raw("naver")}
    assert got == {"new10", "new11", "new20", "new21", "bf0", "bf1", "bf20", "bf21"}
    assert {i["post_id"] for i in ar.load_raw("naver", "20261201T0905Z")} == {"old0", "old1"}


def test_archive_failed_serialisation_leaves_no_file(raw):
    with pytest.raises(TypeError):
        ar.archive("naver", "20261202T0905Z", [{"post_id": "1", "bad": object()}])
    assert not list((raw / "naver").glob("*.jsonl"))
    p = ar.archive("naver", "20261202T0905Z", _items("ok"))
    assert p.name == "20261202T0905Z.jsonl"                         # the failed attempt did not claim the name


# ---------------------------------------------------------------- failed-request records
def test_count_and_drop_failed(caplog):
    items = [{"post_id": "1"}, {"#error": True, "url": "https://x/1"}, None, {"#error": False, "post_id": "2"},
             {"#error": True, "url": "https://x/2"}]
    assert ar.count_failed(items) == 2
    with caplog.at_level(logging.WARNING, logger=ar.log.name):
        kept = ar.drop_failed("naver", items)
    assert [i["post_id"] for i in kept] == ["1", "2"]
    msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(msgs) == 1 and "naver" in msgs[0] and "2 request(s) failed" in msgs[0] and "https://x/1" in msgs[0]


def test_drop_failed_is_quiet_without_errors(caplog):
    with caplog.at_level(logging.WARNING, logger=ar.log.name):
        assert ar.drop_failed("daum", [{"post_id": "1"}]) == [{"post_id": "1"}]
    assert not caplog.records


def test_run_jobs_warns_about_failed_requests(raw, monkeypatch, caplog):
    dataset = [{"post_id": "1"}, {"post_id": "2"}, {"#error": True, "url": "https://x/p3"}, {"#error": True, "url": "https://x/p4"}]

    class FakeClient:
        def __init__(self, token):
            pass

        def actor(self, actor_id):
            return SimpleNamespace(start=lambda **kw: SimpleNamespace(id="apify-run-1"))

        def run(self, rid):
            return SimpleNamespace(get=lambda: SimpleNamespace(status="SUCCEEDED", default_dataset_id="ds1"))

        def dataset(self, ds):
            return SimpleNamespace(iterate_items=lambda: iter(dataset))

    monkeypatch.setattr(ar, "ApifyClient", FakeClient)
    settings = SimpleNamespace(require_keys=lambda: None, apify_token="t", raw={"apify": {"run_timeout_secs": 60}})
    with caplog.at_level(logging.WARNING, logger=ar.log.name):
        res = ar.run_jobs(settings, [SourceJob("naver", "apify/cheerio-scraper", {})], "20261202T0905Z")
    assert [i["post_id"] for i in res["naver"]] == ["1", "2"]        # return type and filtering unchanged
    assert any("naver" in r.getMessage() and "2 request(s) failed" in r.getMessage() for r in caplog.records)
    assert len(ar.load_raw("naver")) == 2
    meta = json.loads((raw / "apify_runs.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert meta["items"] == 2


# ---------------------------------------------------------------- gap detection
START = pd.Timestamp("2026-11-22 09:05", tz="UTC")
CAPS = {"naver": 100, "telegram": 40}


def _series(source, key, first_h, n, last_h=240.0):
    ts = START + pd.to_timedelta(np.linspace(first_h, last_h, n), unit="h")
    is_tg = source == "telegram"
    return pd.DataFrame({
        "source": source, "ticker": None if is_tg else key, "author_id": key if is_tg else None,
        "ts_utc": ts, "post_id": [f"{key}/{1000 + i}" if is_tg else str(1000 + i) for i in range(n)],
    })


def _posts(*frames):
    return pd.concat(frames, ignore_index=True)


def test_detect_gaps_flags_cap_hit_and_late_start():
    posts = _posts(
        _series("naver", "FULL", 1, 500),            # covered from the start: fine
        _series("naver", "LATE", 30, 20),            # few posts, but starts 30 h after the window start
        _series("naver", "CAP", 15, 95),             # at the cap, stops 15 h after the start (> 12 h slack)
        _series("naver", "BOTH", 40, 100),           # both
        _series("naver", "OK", 20, 5),               # 20 h < 24 h: a quiet series, not flagged
        _series("naver", "EDGE", 23.5, 30),          # still under 24 h
        _series("telegram", "chanA", 48, 10),        # late start
        _series("telegram", "chanB", 2, 50),         # fine
    )
    gaps = ar.detect_gaps(posts, START, CAPS)
    assert set(gaps) == {"naver", "telegram"}
    assert gaps["naver"] == ["BOTH", "CAP", "LATE"]                  # sorted by series, plain list[str] as before
    assert gaps["telegram"] == ["chanA"]
    reasons = ar.gap_reasons(posts, START, CAPS)
    assert reasons["naver"] == {"BOTH": "cap_hit+late_start", "CAP": "cap_hit", "LATE": "late_start"}
    assert reasons["telegram"] == {"chanA": "late_start"}


def test_detect_gaps_late_check_can_be_disabled_and_keeps_old_behaviour():
    posts = _posts(_series("naver", "LATE", 30, 20), _series("naver", "CAP", 15, 95), _series("telegram", "chanA", 48, 10))
    assert ar.detect_gaps(posts, START, CAPS, late_h=None) == {"naver": ["CAP"]}


def test_detect_gaps_reports_daum_and_handles_missing_sources(caplog):
    posts = _posts(_series("daum", "005930", 60, 40), _series("naver", "FULL", 1, 500))
    with caplog.at_level(logging.WARNING, logger=ar.log.name):
        gaps = ar.detect_gaps(posts, START, CAPS)
    assert gaps == {"daum": ["005930"]}
    assert any("daum 005930" in r.getMessage() and "late_start" in r.getMessage() for r in caplog.records)
    assert ar.detect_gaps(posts.iloc[0:0], START, CAPS) == {}


def test_backfill_jobs_consumes_late_start_gaps(tmp_path):
    settings = load_settings(env_file=tmp_path / "none.env")           # no .env is read or printed
    as_of = pd.Timestamp("2026-12-02T09:05:00Z")
    start, _ = ar.window(settings, as_of)
    syms = [t.symbol for t in settings.exchanges["KR"].tickers][:2]
    hours = np.linspace(1, 240, 300)

    def naver(sym, first_h, n):
        h = np.linspace(first_h, 240, n)
        return pd.DataFrame({"source": "naver", "ticker": sym, "author_id": None, "ts_utc": start + pd.to_timedelta(h, unit="h"),
                             "post_id": [str(10_000_000 + int(x * 1000)) for x in h]})

    tg_h = np.linspace(70, 240, 12)
    tg = pd.DataFrame({"source": "telegram", "ticker": None, "author_id": "YeouidoStory2",
                       "ts_utc": start + pd.to_timedelta(tg_h, unit="h"),
                       "post_id": [f"YeouidoStory2/{500 + int(x * 3)}" for x in tg_h]})
    posts = _posts(naver(syms[0], 50, 30), naver(syms[1], 1, len(hours)), tg)

    gaps = ar.detect_gaps(posts, start, ar.page_caps(settings))
    assert gaps == {"naver": [syms[0]], "telegram": ["YeouidoStory2"]}

    jobs = {j.source: j for j in ar.backfill_jobs(settings, as_of, posts)}
    assert set(jobs) == {"naver", "telegram"}
    nv_urls = [u["url"] for u in jobs["naver"].run_input["startUrls"]]
    assert nv_urls and all(f"itemCode={syms[0]}&" in u and "&offset=-" in u for u in nv_urls)
    assert not any(syms[1] in u for u in nv_urls)
    tg_urls = [u["url"] for u in jobs["telegram"].run_input["startUrls"]]
    assert tg_urls and all(u.startswith("https://t.me/s/YeouidoStory2?before=") for u in tg_urls)
