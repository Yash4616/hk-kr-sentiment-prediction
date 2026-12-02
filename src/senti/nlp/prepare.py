"""Clean posts, attach tickers, flag spam and duplicates.

Input: the normalised ``posts`` table. Output: one row per (post, ticker) with
``text_clean, lang, is_spam, is_dup``. Posts that mention no tracked ticker are dropped.
"""
from __future__ import annotations

import hashlib
import re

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
    # flooding: one author posting too often on one ticker within an hour
    hour = df["ts_utc"].dt.floor("h")
    counts = df.groupby([df["ticker"], df["author_id"].fillna("?"), hour])["post_id"].transform("count")
    df.loc[(counts > FLOOD_PER_HOUR) & df["author_id"].notna(), "is_spam"] = True

    # duplicates (Telegram forwards / reposted flashes): keep the earliest copy per ticker
    df["text_hash"] = df["text_clean"].map(_norm_hash)
    df = df.sort_values("ts_utc")
    df["is_dup"] = df.duplicated(["ticker", "text_hash"], keep="first") & (df["text_clean"].str.len() >= 15)
    return df.reset_index(drop=True)
