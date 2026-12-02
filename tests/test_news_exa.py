import hashlib
import logging
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from senti.config import ConfigError, load_settings
from senti.ingest import news_exa
from senti.ingest.news_exa import COLUMNS, fetch_all_news, fetch_news, queries_for

START = pd.Timestamp("2026-11-22 00:00", tz="UTC")
END = pd.Timestamp("2026-12-02 00:00", tz="UTC")


@pytest.fixture(scope="module")
def settings():
    return load_settings()


@pytest.fixture
def tencent(settings):
    return settings.ticker("0700"), settings.exchanges["HK"]


@pytest.fixture
def samsung(settings):
    return settings.ticker("005930"), settings.exchanges["KR"]


def item(title, url, date="2026-12-01T10:00:00.000Z", text="body", score=None):
    return SimpleNamespace(title=title, url=url, published_date=date, text=text, score=score)


class FakeExa:
    """Mimics Exa.search_and_contents: returns an object with a ``results`` list."""

    def __init__(self, by_query=None, fail=()):
        self.by_query, self.fail, self.calls = by_query or {}, set(fail), []

    def search_and_contents(self, query, **kwargs):
        self.calls.append((query, kwargs))
        if query in self.fail:
            raise RuntimeError("rate limited")
        return SimpleNamespace(results=self.by_query.get(query, []))


def test_both_queries_are_issued_with_expected_arguments(tencent, samsung):
    fake = FakeExa()
    fetch_news(*tencent, START, END, client=fake, n=7)
    assert [q for q, _ in fake.calls] == ["Tencent Holdings stock", "騰訊 股價"]
    kw = fake.calls[0][1]
    assert kw["category"] == "news" and kw["type"] == "auto" and kw["num_results"] == 7
    assert kw["text"] == {"max_characters": 3000}
    assert kw["start_published_date"] == "2026-11-22T00:00:00.000Z"
    assert kw["end_published_date"] == "2026-12-02T00:00:00.000Z"

    fake = FakeExa()
    fetch_news(*samsung, START, END, client=fake)
    assert [q for q, _ in fake.calls] == ["Samsung Electronics stock", "삼성전자 주가"]


def test_every_configured_ticker_has_english_and_native_query(settings):
    for ex in settings.exchanges.values():
        for t in ex.tickers:
            qs = queries_for(t, ex)
            assert len(qs) == 2 and qs[0] == (f"{t.name} stock", "en")
            native, lang = qs[1]
            assert lang == ("ko" if ex.code == "KR" else "zh")
            assert native.endswith(" 주가" if ex.code == "KR" else " 股價")


def test_dedupe_by_url_across_and_within_queries(tencent):
    fake = FakeExa(
        {
            "Tencent Holdings stock": [item("A story", "https://x.com/a"), item("A story again", "https://x.com/a")],
            "騰訊 股價": [item("Another title", "https://x.com/a"), item("Fresh news", "https://x.com/b")],
        }
    )
    df = fetch_news(*tencent, START, END, client=fake)
    assert df.url.tolist() == ["https://x.com/a", "https://x.com/b"]
    assert df["query"].tolist() == ["Tencent Holdings stock", "騰訊 股價"]  # first occurrence wins


def test_dedupe_by_normalised_title(tencent):
    fake = FakeExa(
        {
            "Tencent Holdings stock": [item("Tencent shares jump 5%!", "https://a.com/1"), item("Other", "https://a.com/2")],
            "騰訊 股價": [
                item("  tencent SHARES jump 5 ", "https://b.com/9"),
                item("騰訊股價大漲", "https://b.com/10"),
                item("騰訊 股價 大漲！", "https://c.com/11"),
            ],
        }
    )
    df = fetch_news(*tencent, START, END, client=fake)
    assert df.url.tolist() == ["https://a.com/1", "https://a.com/2", "https://b.com/10"]


def test_items_without_a_date_are_dropped_and_counted(tencent, caplog):
    fake = FakeExa(
        {
            "Tencent Holdings stock": [
                item("Dated", "https://a.com/1"),
                item("No date", "https://a.com/2", date=None),
                item("Garbage date", "https://a.com/3", date="not a date"),
            ],
        }
    )
    with caplog.at_level(logging.INFO, logger="senti.ingest.news_exa"):
        df = fetch_news(*tencent, START, END, client=fake)
    assert df.title.tolist() == ["Dated"]
    assert "dropped 2 without date" in caplog.text


def test_schema_and_utc_dtypes(tencent):
    fake = FakeExa(
        {
            "Tencent Holdings stock": [
                item("Scored", "https://www.Example.com/news/1", date="2026-12-01T10:00:00+08:00", text="t", score=0.5),
                item("Unscored", "https://news.example.org/2", date="2026-12-01T23:00:13.000Z", text=None),
            ],
            "騰訊 股價": [item("原文", "https://zh.example.com/3")],
        }
    )
    df = fetch_news(*tencent, START, END, client=fake)
    assert list(df.columns) == COLUMNS
    assert str(df.ts_utc.dtype) == "datetime64[ns, UTC]"
    assert df.ts_utc.iloc[0] == pd.Timestamp("2026-12-01 02:00", tz="UTC")
    assert df.exa_score.dtype == float and df.exa_score.iloc[0] == 0.5 and np.isnan(df.exa_score.iloc[1])
    assert df.news_id.iloc[0] == hashlib.sha1(b"https://www.Example.com/news/1").hexdigest()
    assert df.domain.tolist() == ["example.com", "news.example.org", "zh.example.com"]
    assert df.lang.tolist() == ["en", "en", "zh"]
    assert (df.symbol == "0700").all() and (df.exchange == "HK").all()
    assert df.text.tolist() == ["t", "", "body"]


def test_failed_query_is_logged_and_other_query_still_used(tencent, caplog):
    fake = FakeExa({"騰訊 股價": [item("Native hit", "https://z.com/1")]}, fail={"Tencent Holdings stock"})
    with caplog.at_level(logging.WARNING, logger="senti.ingest.news_exa"):
        df = fetch_news(*tencent, START, END, client=fake)
    assert df.title.tolist() == ["Native hit"] and df.lang.tolist() == ["zh"]
    assert "rate limited" in caplog.text


def test_no_results_gives_empty_frame_with_schema(tencent):
    df = fetch_news(*tencent, START, END, client=FakeExa())
    assert df.empty and list(df.columns) == COLUMNS
    assert str(df.ts_utc.dtype) == "datetime64[ns, UTC]" and df.exa_score.dtype == float


def test_missing_key_raises_config_error(tencent):
    with pytest.raises(ConfigError, match=".env"):
        fetch_news(*tencent, START, END, api_key=None)


def test_fetch_all_news_covers_all_tickers_with_one_client(settings, monkeypatch):
    class PerQuery(FakeExa):
        def search_and_contents(self, query, **kwargs):
            self.calls.append((query, kwargs))
            return SimpleNamespace(results=[item(f"Headline for {query}", f"https://x.com/{query.replace(' ', '-')}")])

    fake, made = PerQuery(), []
    monkeypatch.setattr(news_exa, "_make_client", lambda key: made.append(key) or fake)
    df = fetch_all_news(settings, START, END, n=3)
    assert len(made) == 1
    assert len(fake.calls) == 20 and all(kw["num_results"] == 3 for _, kw in fake.calls)
    assert df.symbol.nunique() == 10 and set(df.exchange) == {"HK", "KR"}
    assert set(df.lang) == {"en", "zh", "ko"}
    assert list(df.columns) == COLUMNS


@pytest.mark.live
def test_live_exa_news_for_tencent(settings):
    if not settings.exa_key:
        pytest.skip("EXA_API_KEY not set")
    ticker, exchange = settings.ticker("0700"), settings.exchanges["HK"]
    end = pd.Timestamp.now(tz="UTC")
    df = fetch_news(ticker, exchange, end - pd.Timedelta(days=10), end, api_key=settings.exa_key, n=5)
    assert not df.empty and list(df.columns) == COLUMNS
    assert str(df.ts_utc.dtype) == "datetime64[ns, UTC]"
    assert df.url.is_unique and df.news_id.is_unique
    assert df.ts_utc.between(end - pd.Timedelta(days=11), end + pd.Timedelta(days=1)).all()
    assert df.title.str.len().gt(0).all()
