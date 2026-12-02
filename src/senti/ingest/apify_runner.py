"""Run Apify actors, collect dataset items and archive raw output.

All social data is scraped on the Apify platform with two official actors:
``apify/cheerio-scraper`` (Telegram, Naver, Daum) and ``apify/playwright-scraper``
(LIHKG, which needs a real browser). The page logic lives in ``apify/*.js``.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import pandas as pd
from apify_client import ApifyClient

from senti.config import APIFY_DIR, RAW, Settings

log = logging.getLogger(__name__)
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"


@dataclass
class SourceJob:
    source: str
    actor_id: str
    run_input: dict


def _page_fn(name: str) -> str:
    return (APIFY_DIR / name).read_text(encoding="utf-8")


def window(settings: Settings, as_of: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    end = as_of.tz_convert("UTC")
    return end - pd.Timedelta(days=settings.window_days), end


def telegram_job(settings: Settings, start: pd.Timestamp) -> SourceJob:
    cfg = settings.raw["sources"]["telegram"]
    urls = [
        {"url": f"https://t.me/s/{ch}", "userData": {"channel": ch, "minTs": start.isoformat(), "maxPages": cfg["max_pages_per_channel"], "depth": 0}}
        for ch in cfg["channels"]
    ]
    return SourceJob("telegram", settings.raw["apify"]["cheerio_actor"], {
        "startUrls": urls,
        "pageFunction": _page_fn("telegram_page.js"),
        "proxyConfiguration": {"useApifyProxy": True},
        "maxConcurrency": 6,
        "maxRequestRetries": 3,
        "maxCrawlingDepth": 0,
        "ignoreSslErrors": False,
    })


def naver_job(settings: Settings, start: pd.Timestamp) -> SourceJob:
    cfg = settings.raw["sources"]["naver"]
    tz = settings.exchanges["KR"].tz
    min_local = start.tz_convert(tz).strftime("%Y-%m-%dT%H:%M:%S")
    urls = [
        {
            "url": f"https://m.stock.naver.com/front-api/discussion/list?discussionType=domesticStock&itemCode={t.symbol}&pageSize={cfg['page_size']}",
            "userData": {"symbol": t.symbol, "minLocal": min_local, "maxPages": cfg["max_pages_per_ticker"], "depth": 0},
        }
        for t in settings.exchanges["KR"].tickers
    ]
    return SourceJob("naver", settings.raw["apify"]["cheerio_actor"], {
        "startUrls": urls,
        "pageFunction": _page_fn("naver_page.js"),
        "additionalMimeTypes": ["application/json"],
        "proxyConfiguration": {"useApifyProxy": True},
        "maxConcurrency": 5,
        "maxRequestRetries": 3,
    })


def daum_job(settings: Settings, start: pd.Timestamp, as_of: pd.Timestamp) -> SourceJob:
    cfg = settings.raw["sources"]["daum"]
    tz = settings.exchanges["KR"].tz
    urls = [
        {
            "url": f"https://board2.finance.daum.net/gaia/do/stock/list?bbsId=stock&objCate2=2-{t.symbol}&pageIndex=1",
            "userData": {
                "label": "LIST", "symbol": t.symbol, "page": 1, "maxPages": cfg["max_list_pages_per_ticker"],
                "minDate": start.tz_convert(tz).strftime("%Y-%m-%d"), "todayKst": as_of.tz_convert(tz).strftime("%Y-%m-%d"),
            },
        }
        for t in settings.exchanges["KR"].tickers
    ]
    return SourceJob("daum", settings.raw["apify"]["cheerio_actor"], {
        "startUrls": urls,
        "pageFunction": _page_fn("daum_page.js"),
        "proxyConfiguration": {"useApifyProxy": True},
        "maxConcurrency": 8,
        "maxRequestRetries": 3,
    })


def lihkg_job(settings: Settings, start: pd.Timestamp) -> SourceJob:
    cfg = settings.raw["sources"]["lihkg"]
    hk = settings.exchanges["HK"]
    ticker_terms = sorted({a for t in hk.tickers for a in t.aliases + t.ambiguous_aliases + t.code_aliases if len(a) >= 2})
    ud = {
        "label": "CAT", "minEpoch": int(start.timestamp()), "maxScrolls": cfg["max_scrolls"], "maxThreads": cfg["max_threads"],
        "maxPagesPerThread": cfg["max_pages_per_thread"], "tickerTerms": ticker_terms, "marketTerms": hk.market_words,
    }
    return SourceJob("lihkg", settings.raw["apify"]["playwright_actor"], {
        "startUrls": [{"url": f"https://lihkg.com/category/{cfg['category_id']}", "userData": ud}],
        "pageFunction": _page_fn("lihkg_page.js"),
        "preNavigationHooks": _page_fn("lihkg_prenav.js"),
        "proxyConfiguration": {"useApifyProxy": True},
        "launcher": "chromium",
        "headless": True,
        "maxConcurrency": 4,
        "maxRequestRetries": 3,
        "pageLoadTimeoutSecs": 60,
        "pageFunctionTimeoutSecs": 180,
        "waitUntil": "domcontentloaded",
    })


def build_jobs(settings: Settings, as_of: pd.Timestamp, sources: list[str] | None = None) -> list[SourceJob]:
    start, _ = window(settings, as_of)
    jobs = {
        "telegram": lambda: telegram_job(settings, start),
        "lihkg": lambda: lihkg_job(settings, start),
        "naver": lambda: naver_job(settings, start),
        "daum": lambda: daum_job(settings, start, as_of),
    }
    wanted = sources or [s for ex in settings.exchanges.values() for s in ex.sources]
    return [jobs[s]() for s in wanted]


def run_jobs(settings: Settings, jobs: list[SourceJob], run_id: str) -> dict[str, list[dict]]:
    """Start every job in parallel on Apify, wait for all, download and archive items."""
    settings.require_keys()
    client = ApifyClient(settings.apify_token)
    timeout = int(settings.raw["apify"].get("run_timeout_secs", 3000))
    started = {}
    for job in jobs:
        # the scrapers only write to their own dataset/queue, so limited permissions are enough
        run = client.actor(job.actor_id).start(
            run_input=job.run_input,
            run_timeout=timedelta(seconds=timeout),
            force_permission_level="LIMITED_PERMISSIONS",
        )
        started[job.source] = (job, run.id)
        log.info("started %s on %s run=%s", job.source, job.actor_id, run.id)

    results: dict[str, list[dict]] = {}
    meta_rows = []
    pending = dict(started)
    while pending:
        for source, (job, rid) in list(pending.items()):
            info = client.run(rid).get()
            status = str(info.status.value if hasattr(info.status, "value") else info.status)
            if status in ("SUCCEEDED", "FAILED", "TIMED-OUT", "ABORTED"):
                # keep partial results from failed or timed-out runs too
                items = list(client.dataset(info.default_dataset_id).iterate_items())
                items = [i for i in items if i and not i.get("#error")]
                results[source] = items
                archive(source, run_id, items)
                meta_rows.append({"source": source, "actor_id": job.actor_id, "apify_run_id": rid, "status": status, "items": len(items), "run_id": run_id})
                log.info("%s finished: %s, %d items", source, status, len(items))
                pending.pop(source)
        if pending:
            time.sleep(15)
    with (RAW / "apify_runs.jsonl").open("a", encoding="utf-8") as f:
        for r in meta_rows:
            f.write(json.dumps(r) + "\n")
    return results


def collect_runs(settings: Settings, apify_runs: dict[str, str], run_id: str, wait: bool = True) -> dict[str, int]:
    """Download (and archive) the datasets of already-started Apify runs, e.g. {"naver": "<apify run id>"}."""
    client = ApifyClient(settings.apify_token)
    counts = {}
    for source, rid in apify_runs.items():
        rc = client.run(rid)
        info = rc.wait_for_finish() if wait else rc.get()
        items = [i for i in client.dataset(info.default_dataset_id).iterate_items() if i and not i.get("#error")]
        archive(source, run_id, items)
        counts[source] = len(items)
        with (RAW / "apify_runs.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"source": source, "actor_id": info.act_id, "apify_run_id": rid,
                                "status": str(getattr(info.status, "value", info.status)), "items": len(items), "run_id": run_id}) + "\n")
    return counts


def archive(source: str, run_id: str, items: list[dict]) -> Path:
    d = RAW / source
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{run_id}.jsonl"
    with p.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    return p


def load_raw(source: str, run_id: str | None = None) -> list[dict]:
    """Load archived items for a source (latest run if run_id is None)."""
    d = RAW / source
    files = sorted(d.glob("*.jsonl")) if run_id is None else [d / f"{run_id}.jsonl"]
    if not files:
        return []
    with files[-1].open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
