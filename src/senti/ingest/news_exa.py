"""News ingestion from Exa: an English and a native-language query per ticker.

Results are deduplicated by URL, then by normalised title. Items without a published
date are dropped (they cannot be placed on a bar) and counted in the log.
"""
from __future__ import annotations

import hashlib
import logging
import re
from urllib.parse import urlparse

import numpy as np
import pandas as pd

from ..config import ConfigError, Exchange, Settings, Ticker

log = logging.getLogger(__name__)

COLUMNS = ["news_id", "symbol", "exchange", "title", "text", "url", "domain", "ts_utc", "exa_score", "lang", "query"]
CJK = re.compile(r"[㐀-䶿一-鿿豈-﫿]")
HANGUL = re.compile(r"[ᄀ-ᇿ㄰-㆏가-힣]")
NON_WORD = re.compile(r"[\W_]+")


def _empty() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "news_id": pd.Series(dtype="object"),
            "symbol": pd.Series(dtype="object"),
            "exchange": pd.Series(dtype="object"),
            "title": pd.Series(dtype="object"),
            "text": pd.Series(dtype="object"),
            "url": pd.Series(dtype="object"),
            "domain": pd.Series(dtype="object"),
            "ts_utc": pd.Series(dtype="datetime64[ns, UTC]"),
            "exa_score": pd.Series(dtype="float64"),
            "lang": pd.Series(dtype="object"),
            "query": pd.Series(dtype="object"),
        }
    )[COLUMNS]


def _iso(ts: pd.Timestamp) -> str:
    ts = pd.Timestamp(ts)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    return ts.strftime("%Y-%m-%dT%H:%M:%S.000Z")


def _norm_title(title: str) -> str:
    return NON_WORD.sub("", title.lower())


def _domain(url: str) -> str:
    host = urlparse(url).netloc.lower()
    return host[4:] if host.startswith("www.") else host


def queries_for(ticker: Ticker, exchange: Exchange) -> list[tuple[str, str]]:
    """(query, lang) pairs: English first, then the native-language one when an alias exists."""
    out = [(f"{ticker.name} stock", "en")]
    if exchange.code == "KR":
        alias = next((a for a in ticker.aliases if HANGUL.search(a)), None)
        if alias:
            out.append((f"{alias} 주가", "ko"))
    else:
        alias = next((a for a in ticker.aliases if CJK.search(a)), None)
        if alias:
            out.append((f"{alias} 股價", "zh"))
    return out


def _make_client(api_key: str | None):
    if not api_key:
        raise ConfigError("EXA_API_KEY is missing: add it to the .env file in the project root (see .env.example).")
    from exa_py import Exa

    return Exa(api_key=api_key)


def fetch_news(
    ticker: Ticker,
    exchange: Exchange,
    start_utc: pd.Timestamp,
    end_utc: pd.Timestamp,
    api_key: str | None = None,
    n: int = 15,
    client=None,
) -> pd.DataFrame:
    """News items for one ticker between ``start_utc`` and ``end_utc`` (tz-aware UTC ``ts_utc``)."""
    client = client or _make_client(api_key)
    start_iso, end_iso = _iso(start_utc), _iso(end_utc)

    rows: list[dict] = []
    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    undated = dup_url = dup_title = 0
    for query, lang in queries_for(ticker, exchange):
        try:
            resp = client.search_and_contents(
                query,
                type="auto",
                category="news",
                num_results=n,
                start_published_date=start_iso,
                end_published_date=end_iso,
                text={"max_characters": 3000},
            )
        except Exception as exc:
            log.warning("Exa query %r failed for %s: %s: %s", query, ticker.symbol, type(exc).__name__, exc)
            continue
        for r in getattr(resp, "results", None) or []:
            url = (getattr(r, "url", None) or "").strip()
            if not url:
                continue
            ts = pd.to_datetime(getattr(r, "published_date", None), utc=True, errors="coerce")
            if pd.isna(ts):
                undated += 1
                continue
            title = (getattr(r, "title", None) or "").strip()
            key = _norm_title(title)
            if url in seen_urls:
                dup_url += 1
                continue
            if key and key in seen_titles:
                dup_title += 1
                continue
            seen_urls.add(url)
            if key:
                seen_titles.add(key)
            score = getattr(r, "score", None)
            rows.append(
                {
                    "news_id": hashlib.sha1(url.encode("utf-8")).hexdigest(),
                    "symbol": ticker.symbol,
                    "exchange": exchange.code,
                    "title": title,
                    "text": getattr(r, "text", None) or "",
                    "url": url,
                    "domain": _domain(url),
                    "ts_utc": ts,
                    "exa_score": float(score) if score is not None else np.nan,
                    "lang": lang,
                    "query": query,
                }
            )
    log.info(
        "%s news: kept %d, dropped %d without date, %d duplicate urls, %d duplicate titles",
        ticker.symbol, len(rows), undated, dup_url, dup_title,
    )
    if not rows:
        return _empty()
    out = pd.DataFrame(rows, columns=COLUMNS)
    out["ts_utc"] = pd.to_datetime(out["ts_utc"], utc=True).astype("datetime64[ns, UTC]")
    out["exa_score"] = out["exa_score"].astype("float64")
    return out


def fetch_all_news(settings: Settings, start_utc: pd.Timestamp, end_utc: pd.Timestamp, n: int = 15) -> pd.DataFrame:
    """News for every configured ticker, sharing one Exa client."""
    client = _make_client(settings.exa_key)
    frames = [
        fetch_news(t, ex, start_utc, end_utc, n=n, client=client)
        for ex in settings.exchanges.values()
        for t in ex.tickers
    ]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return _empty()
    return pd.concat(frames, ignore_index=True)[COLUMNS]
