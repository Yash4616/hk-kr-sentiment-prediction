"""Report rendering: structure, ordering, banners, optional inputs and self-containment."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures"))

from make_processed import TICKERS, make_processed  # noqa: E402
from senti.report.build import build_report  # noqa: E402

ROW_RE = re.compile(r'<tr class="lb-row" data-ex="(HK|KR)" data-symbol="([^"]+)"')


def _build(tmp_path: Path, **kw) -> tuple[Path, str]:
    processed = make_processed(tmp_path / "processed", **kw)
    out = build_report(processed, tmp_path / "out" / "report.html")
    return processed, out.read_text(encoding="utf-8")


def _order(html: str, ex: str) -> list[str]:
    return [sym for e, sym in ROW_RE.findall(html) if e == ex]


@pytest.fixture(scope="module")
def default_report(tmp_path_factory):
    return _build(tmp_path_factory.mktemp("default"))


def test_report_renders_both_exchanges_and_every_ticker(default_report):
    _, html = default_report
    assert "HK &amp; KR Retail Sentiment Monitor" in html
    assert 'id="hk"' in html and 'id="kr"' in html
    assert 'id="validation"' in html and 'id="method"' in html
    for symbol, name, ex, *_ in TICKERS:
        assert f'data-symbol="{symbol}"' in html, symbol
        assert f'id="card-{ex}-{symbol}"' in html, symbol
        assert name in html


def test_header_shows_as_of_and_source_coverage(default_report):
    _, html = default_report
    assert "02 Dec 2026 09:00 UTC" in html
    for label in ("LIHKG", "Telegram", "Naver", "Daum"):
        assert label in html


def test_leaderboard_sorted_by_mentions_then_sentiment(default_report):
    processed, html = default_report
    snap = pd.read_parquet(processed / "snapshot.parquet")
    for ex in ("HK", "KR"):
        sub = snap[snap.exchange == ex].sort_values(["mentions", "sent_score"], ascending=[False, False])
        assert _order(html, ex) == sub.symbol.tolist()


def test_ties_in_mentions_fall_back_to_sentiment_score(tmp_path):
    processed = make_processed(tmp_path / "processed")
    snap = pd.read_parquet(processed / "snapshot.parquet")
    hk = snap.exchange == "HK"
    snap.loc[hk, "mentions"] = 500
    snap.loc[hk & (snap.symbol == "1211"), "sent_score"] = 0.9
    snap.loc[hk & (snap.symbol == "0700"), "sent_score"] = -0.9
    snap.to_parquet(processed / "snapshot.parquet", index=False)
    html = build_report(processed, tmp_path / "r.html").read_text(encoding="utf-8")
    order = _order(html, "HK")
    assert order[0] == "1211"
    assert order[-1] == "0700"
    expected = snap[hk].sort_values("sent_score", ascending=False).symbol.tolist()
    assert order == expected


@pytest.mark.parametrize("source,label", [("lihkg", "LIHKG"), ("telegram", "Telegram"), ("naver", "Naver"), ("daum", "Daum")])
def test_report_renders_with_missing_source(tmp_path, source, label):
    _, html = _build(tmp_path, drop_source=source)
    assert 'class="banner warn"' in html
    assert f"{label} returned no posts" in html
    for symbol, *_ in TICKERS:
        assert f'data-symbol="{symbol}"' in html


def test_no_warning_banner_when_every_source_has_posts(default_report):
    _, html = default_report
    assert 'class="banner warn"' not in html


def test_report_renders_without_live_file(tmp_path):
    processed, html = _build(tmp_path, with_live=False)
    assert not (processed / "live_predictions.csv").exists()
    assert "No live forecasts have been recorded yet" in html


@pytest.mark.parametrize("content", ["", "made_at_utc,exchange,symbol\n"])
def test_report_renders_with_empty_live_file(tmp_path, content):
    processed = make_processed(tmp_path / "processed", with_live=False)
    (processed / "live_predictions.csv").write_text(content, encoding="utf-8")
    html = build_report(processed, tmp_path / "r.html").read_text(encoding="utf-8")
    assert "No live forecasts have been recorded yet" in html


def test_live_scorecard_lists_scored_and_pending_rows(default_report):
    _, html = default_report
    assert "Live next-bar scorecard" in html
    assert "pending" in html
    assert "hit" in html


def test_file_is_self_contained(default_report):
    _, html = default_report
    assert not re.search(r"<script[^>]*\bsrc\s*=", html, re.I)
    assert not re.search(r"<link[^>]*\brel\s*=\s*[\"']?stylesheet", html, re.I)
    assert not re.search(r"<link[^>]*\bhref\s*=\s*[\"']?https?:", html, re.I)
    assert "@import" not in html
    assert not re.search(r"url\(\s*[\"']?https?:", html, re.I)
    assert not re.search(r"<(img|iframe|source|video|audio)[^>]*\bsrc\s*=\s*[\"']?https?:", html, re.I)
    # plotly.js is embedded exactly once
    assert html.count("plotly.js v") == 1
    assert len(html) > 1_000_000


def test_user_text_is_escaped_and_unsafe_links_dropped(tmp_path):
    processed = make_processed(tmp_path / "processed")
    items = json.loads((processed / "top_items.json").read_text(encoding="utf-8"))
    items["0700"]["posts"][0]["text"] = "<script>alert('x')</script> bullish"
    items["0700"]["posts"][0]["url"] = "javascript:alert(1)"
    items["0700"]["news"][0]["title"] = "<img src=x onerror=alert(1)>"
    (processed / "top_items.json").write_text(json.dumps(items), encoding="utf-8")
    html = build_report(processed, tmp_path / "r.html").read_text(encoding="utf-8")
    assert "<script>alert" not in html
    assert "<img src=x" not in html
    assert 'href="javascript:' not in html
    assert "&lt;script&gt;alert" in html


def test_missing_optional_inputs_do_not_crash(tmp_path):
    processed = make_processed(tmp_path / "processed")
    for name in ("bars_60m.parquet", "bar_features.parquet", "oos_predictions.parquet", "top_items.json", "metrics.json"):
        (processed / name).unlink()
    html = build_report(processed, tmp_path / "r.html").read_text(encoding="utf-8")
    for symbol, *_ in TICKERS:
        assert f'data-symbol="{symbol}"' in html
    assert "No hourly price bars are available" in html
    assert "No model metrics were written" in html
    assert "No posts for this ticker in the window." in html


def test_nan_metrics_and_empty_pieces_render_as_dashes(tmp_path):
    processed = make_processed(tmp_path / "processed")
    metrics = json.loads((processed / "metrics.json").read_text(encoding="utf-8"))
    metrics["HK"]["models"]["momentum"]["mae"] = float("nan")
    metrics["HK"]["models"]["momentum"]["hit_p"] = None
    metrics["HK"]["permutation"]["null"] = []
    metrics["HK"]["dm_test"]["p"] = float("nan")
    metrics["HK"]["holdout"] = None
    metrics["HK"]["ablation"] = []
    metrics["KR"]["daily"] = None
    del metrics["sentiment_check"]["KR"]
    (processed / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    html = build_report(processed, tmp_path / "r.html").read_text(encoding="utf-8")
    assert "—" in html
    assert "No permutation test result" in html
    assert "No hold-out result" in html
    assert "No ablation results" in html
    assert "not available for this exchange" in html
    assert "No hand-labelled accuracy check" in html


def test_empty_snapshot_renders_notice(tmp_path):
    processed = make_processed(tmp_path / "processed")
    snap = pd.read_parquet(processed / "snapshot.parquet").iloc[0:0]
    snap.to_parquet(processed / "snapshot.parquet", index=False)
    html = build_report(processed, tmp_path / "r.html").read_text(encoding="utf-8")
    assert "nothing to rank" in html


def test_low_coverage_ticker_is_flagged_not_hidden(default_report):
    processed, html = default_report
    snap = pd.read_parquet(processed / "snapshot.parquet")
    low = snap[snap.coverage == "low"].symbol.tolist()
    assert low
    assert "low coverage" in html
    for symbol in low:
        assert f'data-symbol="{symbol}"' in html


def test_missing_snapshot_raises_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_report(tmp_path, tmp_path / "r.html")


def test_report_accepts_string_paths_and_creates_parent_dirs(tmp_path):
    processed = make_processed(tmp_path / "processed")
    out = build_report(str(processed), str(tmp_path / "a" / "b" / "r.html"))
    assert out.exists() and out.suffix == ".html"


# ---------------------------------------------------------------- "Does chatter lead price?"
def _chatter_html(html: str) -> str:
    start = html.index('id="chatter"')
    return html[start: html.index('id="method"', start)]


def test_chatter_tab_renders_between_validation_and_method(default_report):
    processed, html = default_report
    assert (processed / "leadlag.json").exists() and (processed / "events.json").exists()
    assert html.index('data-tab="validation"') < html.index('data-tab="chatter"') < html.index('data-tab="method"')
    assert html.index('id="validation"') < html.index('id="chatter"') < html.index('id="method"')
    sec = _chatter_html(html)
    assert "<h2>Does chatter lead price?</h2>" in sec
    for ex in ("HK", "KR"):
        assert f'id="fig-leadlag-{ex}"' in sec and f'id="fig-events-{ex}"' in sec
    # chart annotations travel inside the figure JSON
    assert "sentiment leads" in html and "price leads" in html
    assert "has not been written yet" not in sec


def test_chatter_verdicts_and_examples_are_shown(default_report):
    processed, html = default_report
    sec = _chatter_html(html)
    ll = json.loads((processed / "leadlag.json").read_text(encoding="utf-8"))
    ev = json.loads((processed / "events.json").read_text(encoding="utf-8"))
    for ex in ("HK", "KR"):
        assert ll[ex]["verdict"].replace("-", "−") in sec
        assert ev[ex]["verdict"].replace("-", "−") in sec
        for e in ev[ex]["examples"]:
            assert f'<span class="code">{e["symbol"]}</span>' in sec
            assert e["time_local"] in sec
    assert "Strongest correlation in each direction" in sec


def test_chatter_section_renders_without_the_files(tmp_path):
    processed, html = _build(tmp_path, with_analysis=False)
    assert not (processed / "leadlag.json").exists() and not (processed / "events.json").exists()
    sec = _chatter_html(html)
    assert "The lead/lag result (leadlag.json) has not been written yet" in sec
    assert "The event study (events.json) has not been written yet" in sec
    assert 'id="fig-leadlag-HK"' not in html and 'id="fig-events-KR"' not in html
    for symbol, *_ in TICKERS:  # the rest of the report is untouched
        assert f'data-symbol="{symbol}"' in html


def test_chatter_section_with_only_one_file(tmp_path):
    processed = make_processed(tmp_path / "processed")
    (processed / "events.json").unlink()
    sec = _chatter_html(build_report(processed, tmp_path / "r.html").read_text(encoding="utf-8"))
    assert 'id="fig-leadlag-HK"' in sec and 'id="fig-events-HK"' not in sec
    assert "The event study (events.json) has not been written yet" in sec
    assert "The event study was not written for this exchange" in sec or "has not been written yet" in sec


def test_chatter_section_survives_unreadable_or_partial_files(tmp_path):
    processed = make_processed(tmp_path / "processed")
    (processed / "leadlag.json").write_text("{not json", encoding="utf-8")
    ev = json.loads((processed / "events.json").read_text(encoding="utf-8"))
    del ev["KR"]
    ev["HK"]["bull"].update(n=0, mean=[None] * 12, lo=[None] * 12, hi=[None] * 12)
    ev["HK"]["bear"].update(n=0, mean=[None] * 12, lo=[None] * 12, hi=[None] * 12)
    ev["HK"]["baseline"] = [None] * 12
    ev["HK"]["examples"] = [{"symbol": "0700", "time_local": None, "mentions": None, "sent": None, "ret_6h_pct": None}, "junk"]
    (processed / "events.json").write_text(json.dumps(ev), encoding="utf-8")
    sec = _chatter_html(build_report(processed, tmp_path / "r.html").read_text(encoding="utf-8"))
    assert "leadlag.json) could not be read" in sec
    assert "events.json has no result for South Korea" in sec
    assert "No buzz spike met the rule, so there is nothing to plot" in sec
    assert 'id="fig-events-HK"' not in sec


def test_chatter_text_from_the_files_is_escaped(tmp_path):
    processed = make_processed(tmp_path / "processed")
    ll = json.loads((processed / "leadlag.json").read_text(encoding="utf-8"))
    ll["HK"]["verdict"] = "<script>alert('x')</script> price leads"
    (processed / "leadlag.json").write_text(json.dumps(ll), encoding="utf-8")
    html = build_report(processed, tmp_path / "r.html").read_text(encoding="utf-8")
    assert "<script>alert" not in html
    assert "&lt;script&gt;alert" in html
