"""Ticker mention matching with precision rules for ambiguous and numeric aliases."""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

from senti.config import Exchange

GENERIC_FINANCE_WORDS: tuple[str, ...] = (
    "股", "股價", "股价", "股票", "升", "跌", "買", "买", "沽", "業績", "业绩", "財報", "财报", "港股",
    "目標價", "目标价", "市值", "主力", "派息", "回購", "回购", "漲", "涨", "插水", "炒", "牛", "熊",
    "港元", "美元", "收市", "收盘", "收盤", "開市", "开盘", "盤", "盘", "財報", "营收", "營收", "盈利",
    "주가", "주식", "매수", "매도", "상승", "하락", "종목", "실적",
    "stock", "shares", "share price", "earnings", "ipo",
)

# A number followed by one of these is a quantity or a price, not a stock code.
_UNITS = r"%|％|美元|港元|港幣|港币|美金|日元|日圓|人民幣|人民币|歐元|欧元|元|蚊|塊|块|萬|万|億|亿|噸|吨|年(?![報报度])|點(?![解睇樣算做揀會])|点|원|만|억|년|개|달러|USD|HKD|KRW"
_PRE = r"(?<![0-9A-Za-z])(?<!\d[.,])"
_POST = rf"(?![0-9A-Za-z])(?!\.\d)(?!\s?(?:{_UNITS}))"
_HK_SUFFIX = r"(?:\.|\s)?HK(?![A-Za-z])"


@lru_cache(maxsize=2048)
def _alias_re(alias: str) -> re.Pattern[str]:
    """Substring pattern; pure-ASCII aliases are case-insensitive with word boundaries."""
    esc = re.escape(alias).replace(r"\ ", r"\s+")
    if alias.isascii():
        return re.compile(rf"(?<![A-Za-z0-9]){esc}(?![A-Za-z0-9])", re.I)
    return re.compile(esc, re.I)


@lru_cache(maxsize=2048)
def _code_re(code: str) -> re.Pattern[str]:
    """Standalone-number pattern; codes under 4 digits need '#', '$' or an HK suffix."""
    c = re.escape(code)
    if len(code) >= 4:
        return re.compile(rf"{_PRE}{c}(?:{_HK_SUFFIX}|{_POST})", re.I)
    return re.compile(rf"{_PRE}(?:(?<=[#$＃＄]){c}{_POST}|{c}{_HK_SUFFIX})", re.I)


@lru_cache(maxsize=64)
def _finance_re(words: tuple[str, ...]) -> re.Pattern[str]:
    parts = []
    for w in sorted(set(words), key=len, reverse=True):
        esc = re.escape(w)
        parts.append(rf"(?<![A-Za-z]){esc}(?![A-Za-z])" if w.isascii() else esc)
    return re.compile("|".join(parts), re.I)


def _any(text: str, aliases: list[str]) -> bool:
    return any(_alias_re(a).search(text) for a in aliases if a)


def match_tickers(text: str, exchange: Exchange) -> list[str]:
    """Return sorted unique ticker symbols of `exchange` mentioned in `text`."""
    text = unicodedata.normalize("NFKC", text or "")
    if not text:
        return []
    fin = _finance_re(tuple(GENERIC_FINANCE_WORDS) + tuple(exchange.market_words))
    has_fin: bool | None = None
    found: set[str] = set()
    for t in exchange.tickers:
        hit = _any(text, t.aliases) or any(_code_re(c).search(text) for c in t.code_aliases if c)
        if not hit and t.ambiguous_aliases and _any(text, t.ambiguous_aliases):
            if has_fin is None:
                has_fin = fin.search(text) is not None
            hit = has_fin
        if hit:
            found.add(t.symbol)
    return sorted(found)
