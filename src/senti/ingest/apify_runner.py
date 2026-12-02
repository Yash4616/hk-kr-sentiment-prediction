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

import numpy as np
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


def telegram_channels(settings: Settings) -> dict[str, str]:
    """channel -> exchange, for every exchange that lists telegram as a source."""
    chans = settings.raw["sources"]["telegram"]["channels"]
    if isinstance(chans, list):                       # older single-exchange config
        chans = {"HK": chans}
    return {c: ex for ex, lst in chans.items() if "telegram" in settings.exchanges[ex].sources for c in lst}


def telegram_job(settings: Settings, start: pd.Timestamp, exchanges: list[str] | None = None) -> SourceJob:
    cfg = settings.raw["sources"]["telegram"]
    urls = [
        {"url": f"https://t.me/s/{ch}", "userData": {"channel": ch, "exchange": ex, "minTs": start.isoformat(),
                                                    "maxPages": cfg["max_pages_per_channel"], "depth": 0}}
        for ch, ex in telegram_channels(settings).items() if exchanges is None or ex in exchanges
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


def moomoo_job(settings: Settings, start: pd.Timestamp) -> SourceJob:
    cfg = settings.raw["sources"]["moomoo"]
    urls = [
        {
            "url": f"{cfg['feed_url']}?type=500&load_list_type=1&stock_id={cfg['stock_ids'][t.symbol]}&more_mark=&sequence=",
            "userData": {"symbol": t.symbol, "minEpoch": int(start.timestamp()), "maxPages": cfg["max_pages_per_ticker"], "depth": 0},
        }
        for t in settings.exchanges["HK"].tickers if t.symbol in cfg["stock_ids"]
    ]
    return SourceJob("moomoo", settings.raw["apify"]["cheerio_actor"], {
        "startUrls": urls,
        "pageFunction": _page_fn("moomoo_page.js"),
        "additionalMimeTypes": ["application/json"],
        "proxyConfiguration": {"useApifyProxy": True},
        "maxConcurrency": 3,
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


def blind_job(settings: Settings, start: pd.Timestamp | None = None) -> SourceJob:
    cfg = settings.raw["sources"]["blind"]
    urls = [
        {"url": f"https://www.teamblind.com/kr/company/{name}/posts",
         "userData": {"label": "LIST", "symbol": str(sym), "company": name, "page": 1, "maxPages": cfg["max_list_pages"],
                      **({"minTs": start.isoformat()} if start is not None else {})}}
        for sym, name in cfg["companies"].items()
    ]
    return SourceJob("blind", settings.raw["apify"]["cheerio_actor"], {
        "startUrls": urls,
        "pageFunction": _page_fn("blind_page.js"),
        "proxyConfiguration": {"useApifyProxy": True},
        "maxConcurrency": 6,
        "maxRequestRetries": 3,
    })


def build_jobs(settings: Settings, as_of: pd.Timestamp, sources: list[str] | None = None) -> list[SourceJob]:
    start, _ = window(settings, as_of)
    jobs = {
        "telegram": lambda: telegram_job(settings, start),
        "lihkg": lambda: lihkg_job(settings, start),
        "naver": lambda: naver_job(settings, start),
        "daum": lambda: daum_job(settings, start, as_of),
        "moomoo": lambda: moomoo_job(settings, start),
        "blind": lambda: blind_job(settings, start),
    }
    wanted = sources or list(dict.fromkeys(s for ex in settings.exchanges.values() for s in ex.sources))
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
                items = drop_failed(source, items)   # failed-request records are dropped, but never silently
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


def count_failed(items: list[dict]) -> int:
    """Number of cheerio-scraper failed-request records (``#error`` true) among the dataset items."""
    return sum(1 for i in items if i and i.get("#error"))


def drop_failed(source: str, items: list[dict]) -> list[dict]:
    """Items without the failed-request records; logs a warning with their count (and a few urls)."""
    failed = [i for i in items if i and i.get("#error")]
    if failed:
        urls = [i.get("url") for i in failed[:3]]
        log.warning("%s: %d request(s) failed after all retries (#error records, dropped; data may be truncated), e.g. %s",
                    source, len(failed), urls)
    return [i for i in items if i and not i.get("#error")]


def archive(source: str, run_id: str, items: list[dict]) -> Path:
    """Write items to ``RAW/<source>/<run_id>.jsonl``; an existing file is never overwritten.

    A second archive of the same run id (e.g. a repeated backfill) goes to ``<run_id>_2.jsonl``,
    ``<run_id>_3.jsonl`` ... which ``load_raw`` merges with the first file (``<run_id>_<part>.jsonl``).
    """
    d = RAW / source
    d.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items)   # serialise first: no partial files
    n = 1
    while True:
        p = d / (f"{run_id}.jsonl" if n == 1 else f"{run_id}_{n}.jsonl")
        try:
            f = p.open("x", encoding="utf-8")        # exclusive create: atomic check-and-claim
        except FileExistsError:
            n += 1
            continue
        with f:
            f.write(payload)
        break
    if n > 1:
        log.warning("%s: %s.jsonl already exists, archived as %s instead of overwriting", source, run_id, p.name)
    return p


def load_raw(source: str, run_id: str | None = None) -> list[dict]:
    """Load archived items for a source: every file of one run (main + backfill parts).

    ``run_id`` defaults to the latest run. Files are named ``<run_id>.jsonl`` or ``<run_id>_<part>.jsonl``.
    """
    d = RAW / source
    files = sorted(d.glob("*.jsonl"))
    if not files:
        return []
    base = run_id or max(f.stem.split("_")[0] for f in files if not f.stem.startswith("0000"))
    items = []
    for f in files:
        if f.stem == base or f.stem.startswith(base + "_"):
            with f.open(encoding="utf-8") as fh:
                items += [json.loads(line) for line in fh if line.strip()]
    return items


def _chains(hi: float, lo: float, n: int) -> list[tuple[int, int | None]]:
    """Split the id range (lo, hi] into n chains: (start id, stop id) pairs, newest first; the last has no stop id."""
    b = np.linspace(hi, lo, n + 1).astype(int)
    return [(int(b[i]), int(b[i + 1]) if i < n - 1 else None) for i in range(n)]


GAP_SERIES = (("naver", "ticker"), ("telegram", "author_id"), ("daum", "ticker"))   # (source, series key column)


def gap_reasons(posts: pd.DataFrame, start: pd.Timestamp, caps: dict[str, int], slack_h: float = 12,
                late_h: float | None = 24) -> dict[str, dict[str, str]]:
    """``{source: {series: reason}}`` for series that probably stop short of the window start.

    ``cap_hit``    : post count at (>= 90% of) the page cap and the earliest post is > ``slack_h`` after the window start.
    ``late_start``: the earliest in-window post is > ``late_h`` after the window start, whatever the count
                    (a chain that died early, e.g. on a blocked page). ``late_h=None`` switches this off.
    Both: ``cap_hit+late_start``. Series without any in-window post cannot be seen here."""
    out: dict[str, dict[str, str]] = {}
    for src, key in GAP_SERIES:
        p = posts[posts["source"] == src]
        if p.empty:
            continue
        stats = p.groupby(key)["ts_utc"].agg(["min", "size"])
        cap = caps.get(src)
        for k, row in stats.iterrows():
            why = []
            if cap and row["min"] > start + pd.Timedelta(hours=slack_h) and row["size"] >= 0.9 * cap:
                why.append("cap_hit")
            if late_h is not None and row["min"] > start + pd.Timedelta(hours=late_h):
                why.append("late_start")
            if why:
                out.setdefault(src, {})[str(k)] = "+".join(why)
    return out


def detect_gaps(posts: pd.DataFrame, start: pd.Timestamp, caps: dict[str, int], slack_h: float = 12,
                late_h: float | None = 24) -> dict[str, list[str]]:
    """Series with a coverage gap at the start of the window, as ``{source: [series, ...]}``.

    Flags series that hit their page cap and stop well after the window start (``cap_hit``) and series
    whose earliest in-window post is more than ``late_h`` hours after the window start (``late_start``,
    a likely truncated chain), each logged with its reason (see ``gap_reasons`` for the reasons as data).
    ``backfill_jobs`` consumes this dict and re-walks every listed naver/telegram series back from its
    earliest known post, which is the right remedy for both reasons; other sources (daum) are only reported."""
    found = gap_reasons(posts, start, caps, slack_h, late_h)
    for src, series in found.items():
        for k, why in series.items():
            log.warning("coverage gap: %s %s (%s), window starts %s", src, k, why, start)
    return {src: list(series) for src, series in found.items()}


def page_caps(settings: Settings) -> dict[str, int]:
    """Maximum number of posts one series can return before its page cap stops it."""
    src = settings.raw["sources"]
    return {"naver": src["naver"]["max_pages_per_ticker"] * src["naver"]["page_size"],
            "telegram": src["telegram"]["max_pages_per_channel"] * 20}


def backfill_jobs(settings: Settings, as_of: pd.Timestamp, posts: pd.DataFrame, n_chains: int = 8) -> list[SourceJob]:
    """Fill coverage gaps with several parallel paging chains that start at evenly spaced post ids.

    Naver post ids are site-wide and increase with time, so the id at the window start is interpolated
    from fully covered tickers. Telegram message ids increase per channel, so each channel's id rate
    is extrapolated back to the window start (with a 15% margin)."""
    start, _ = window(settings, as_of)
    gaps = detect_gaps(posts, start, page_caps(settings))
    jobs = []
    if gaps.get("naver"):
        nv = posts[posts["source"] == "naver"].assign(pid=lambda d: d["post_id"].astype(np.int64)).sort_values("ts_utc")
        t_ns = nv["ts_utc"].dt.as_unit("ns").astype("int64").to_numpy()
        id_at_start = int(np.interp(start.as_unit("ns").value, t_ns, nv["pid"].to_numpy()))
        min_local = start.tz_convert(settings.exchanges["KR"].tz).strftime("%Y-%m-%dT%H:%M:%S")
        base = "https://m.stock.naver.com/front-api/discussion/list?discussionType=domesticStock&itemCode={}&pageSize=100"
        urls = []
        for sym in gaps["naver"]:
            lo_have = int(nv.loc[nv["ticker"] == sym, "pid"].min())
            for hi, stop in _chains(lo_have, id_at_start - 2000, n_chains):
                ud = {"symbol": sym, "minLocal": min_local, "maxPages": 400, "depth": 0}
                if stop:
                    ud["stopBelowId"] = stop
                urls.append({"url": base.format(sym) + f"&offset=-{hi}", "userData": ud})
        jobs.append(SourceJob("naver", settings.raw["apify"]["cheerio_actor"], {
            "startUrls": urls, "pageFunction": _page_fn("naver_page.js"), "additionalMimeTypes": ["application/json"],
            "proxyConfiguration": {"useApifyProxy": True}, "maxConcurrency": 16, "maxRequestRetries": 3,
        }))
    if gaps.get("telegram"):
        tg = posts[posts["source"] == "telegram"].assign(mid=lambda d: d["post_id"].str.split("/").str[1].astype(np.int64))
        urls = []
        for ch in gaps["telegram"]:
            c = tg[tg["author_id"] == ch]
            rate = (c["mid"].max() - c["mid"].min()) / max(1.0, (c["ts_utc"].max() - c["ts_utc"].min()).total_seconds())
            lo_have = int(c["mid"].min())
            est_start = int(lo_have - rate * (c["ts_utc"].min() - start).total_seconds() * 1.15)
            for hi, stop in _chains(lo_have, max(1, est_start), max(2, n_chains // 2)):
                ud = {"channel": ch, "exchange": telegram_channels(settings).get(ch, "HK"), "minTs": start.isoformat(), "maxPages": 400, "depth": 0}
                if stop:
                    ud["stopBeforeId"] = stop
                urls.append({"url": f"https://t.me/s/{ch}?before={hi}", "userData": ud})
        jobs.append(SourceJob("telegram", settings.raw["apify"]["cheerio_actor"], {
            "startUrls": urls, "pageFunction": _page_fn("telegram_page.js"),
            "proxyConfiguration": {"useApifyProxy": True}, "maxConcurrency": 8, "maxRequestRetries": 3,
        }))
    return jobs
