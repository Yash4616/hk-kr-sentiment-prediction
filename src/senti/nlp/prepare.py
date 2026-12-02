"""Clean posts, attach tickers, flag spam and duplicates.

Input: the normalised ``posts`` table. Output: one row per (post, ticker) with
``text_clean, lang, is_spam, is_dup``. Posts that mention no tracked ticker are dropped.
"""
from __future__ import annotations

import hashlib
import re

import numpy as np
import pandas as pd

from senti.config import Settings
from senti.nlp.clean import clean
from senti.nlp.lang import detect_lang
from senti.nlp.tickers import match_tickers

FLOOD_PER_HOUR = 12


def _norm_hash(text: str) -> str:
    core = re.sub(r"[\W_]+", "", text.lower())
    return hashlib.sha1(core.encode("utf-8")).hexdigest()[:16]


def _tickers_for(row, settings: Settings) -> list[str]:
    if isinstance(row.ticker, str) and row.ticker:
        return [row.ticker]
    ex = settings.exchanges[row.exchange]
    found = match_tickers(row.text_clean, ex)
    if found:
        return found
    if row.source == "lihkg" and row.context:
        # a reply in a thread whose title names exactly one ticker inherits it
        from_title = match_tickers(clean(row.context), ex)
        if len(from_title) == 1:
            return from_title
    return []


def _trailing_hour_counts(df: pd.DataFrame) -> pd.Series:
    out = pd.Series(1, index=df.index)
    ns = df["ts_utc"].dt.as_unit("ns").astype("int64")
    for _, idx in df[df["author_id"].notna()].groupby(["ticker", "author_id"]).groups.items():
        t = ns.loc[idx].to_numpy()
        order = np.argsort(t, kind="stable")
        ts = t[order]
        cnt = np.arange(len(ts)) - np.searchsorted(ts, ts - 3_600_000_000_000, side="left") + 1
        out.loc[np.asarray(idx)[order]] = cnt
    return out


def prepare_posts(posts: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    df = posts.copy()
    df["ticker"] = df["ticker"].astype(object).where(df["ticker"].notna(), None)
    df["text_clean"] = df["text"].map(clean)
    df["lang"] = df["text_clean"].map(detect_lang)
    df["tickers"] = [_tickers_for(r, settings) for r in df.itertuples(index=False)]
    df = df[df["tickers"].map(len) > 0].explode("tickers")
    df["ticker"] = df["tickers"].astype(str)
    df = df.drop(columns=["tickers"])

    # spam: empty / link-only / single character posts
    df["is_spam"] = df["text_clean"].str.len() < 2
    # flooding: an author's posts on one ticker in the 60 minutes up to (and including) each post;
    # only earlier posts are counted, so the flag never depends on the future
    df = df.sort_values("ts_utc").reset_index(drop=True)
    df.loc[df["author_id"].notna() & (_trailing_hour_counts(df) > FLOOD_PER_HOUR), "is_spam"] = True

    # duplicates (Telegram forwards / reposted flashes): keep the earliest copy per ticker
    df["text_hash"] = df["text_clean"].map(_norm_hash)
    df = df.sort_values("ts_utc")
    df["is_dup"] = df.duplicated(["ticker", "text_hash"], keep="first") & (df["text_clean"].str.len() >= 15)
    return df.reset_index(drop=True)
