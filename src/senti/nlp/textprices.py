"""Extract price levels that retail traders quote in posts (targets, supports, resistances)."""
from __future__ import annotations

import re

_N = r"(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
_DASH = r"[-~～–—至到]"
_RANGE = rf"(?P<a>{_N})(?:\s?{_DASH}\s?(?P<b>{_N}))?"
_CURRENCY = r"(?:(?:HK|US)?\$|HKD|USD)\s?"

# Quantities and dates that follow a number: not a price level.
_AFTER_REJECT = re.compile(r"\s?(?:%|％|percent|pct\b|bps\b|倍|年|月|日|號|号|週|周|點|点|\.?HK|\.K[SQ])|[A-Za-z0-9]", re.I)
_MARKER_AFTER = re.compile(r"\s?(?:蚊|港元|元|港幣|港币|HKD|USD|원|dollars?\b|bucks?\b)", re.I)
_MARKER_BEFORE = re.compile(r"(?:\$|HKD\s?|USD\s?)\s?$", re.I)

_ZH_BEFORE_KW = (
    "目標價", "目标价", "目標", "目标", "阻力位", "阻力", "支持位", "支持", "支撐", "支撑", "撐", "撑",
    "守住", "守", "企穩", "企稳", "見", "见", "跌穿", "升穿", "突破", "跌破", "升破", "上破", "下破",
    "止蝕", "止损", "止損", "關口", "关口",
)
_ZH_AFTER_KW = ("撐", "撑", "支持", "支撐", "支撑", "阻力", "企穩", "企稳", "守")
_ZH_MARKER = ("蚊", "港元", "元", "港幣", "港币", "HKD")

_EN_KW = (
    r"(?:price\s+target|target\s+price|target|tp|pt|support|resistance|stop\s+loss|stop|sl|entry|floor|ceiling|"
    r"breakout|break(?:s|ing)?\s+(?:above|below)|holds?\s+above|reclaim(?:s|ing)?)"
)
_EN_FILL = r"(?:\s*(?:[@:=]|\b(?:at|of|near|around|to|is|zone|level|area)\b))*\s*"

_ZH_PATTERNS = (
    re.compile(rf"(?:{'|'.join(_ZH_BEFORE_KW)})\s?(?:{_CURRENCY})?{_RANGE}"),
    re.compile(rf"(?<![\dA-Za-z.,]){_RANGE}\s?(?:{'|'.join(_ZH_MARKER + _ZH_AFTER_KW)})"),
)
_EN_PATTERNS = (
    re.compile(rf"\b{_EN_KW}(?![A-Za-z]){_EN_FILL}(?:{_CURRENCY})?{_RANGE}", re.I),
    re.compile(rf"(?:HK|US)?\$\s?{_RANGE}", re.I),
    re.compile(rf"\b(?:HKD|USD)\s?{_RANGE}", re.I),
    re.compile(rf"(?<![\dA-Za-z.,]){_RANGE}\s?(?:HKD|USD|dollars?|bucks?)\b", re.I),
)

_KO_AMOUNT = re.compile(
    rf"(?<![\d.,])(?:(?P<groups>(?:{_N}\s?[억만천백]\s?)+)(?P<tail>{_N})?|(?P<plain>{_N}))(?:\s?(?P<won>원))?"
)
_KO_GROUP = re.compile(rf"({_N})\s?([억만천백])")
_KO_UNIT = {"억": 1e8, "만": 1e4, "천": 1e3, "백": 1e2}
_KO_COUNT_AFTER = re.compile(r"\s?(?:명|개|주(?!가)|건|배|%|％|년|월|일|대|곳|회|위|살|세|차|조|분|시|번)")
_KO_KW = "목표주가|목표가|목표|지지선|지지|저항선|저항|손절가|손절|매수가|매도가|평단가|평단"
_KO_BARE = (
    re.compile(rf"(?:{_KO_KW})\s?[:：]?\s?(?P<a>{_N})(?!\s?[만천억백원\d])"),
    re.compile(rf"(?<![\d.,])(?P<a>{_N})\s?(?:지지선|지지|저항선|저항)"),
)


def _num(raw: str) -> float:
    return float(raw.replace(",", ""))


def _accept(text: str, start: int, end: int, marker: bool = False, floor: float = 0.0) -> float | None:
    """Return the number at text[start:end] when it looks like a price, else None."""
    raw = text[start:end]
    value = _num(raw)
    if value <= 0 or value < floor:
        return None
    if len(raw) > 1 and raw[0] == "0" and raw[1].isdigit():  # stock code such as 0700 or 005930
        return None
    if start and text[start - 1] in "#＃":  # "#700" is a ticker tag
        return None
    if _AFTER_REJECT.match(text, end):
        return None
    if not marker and "." not in raw and "," not in raw and 1990 <= value <= 2035:  # bare year
        return None
    return value


def _scan(text: str, patterns: tuple[re.Pattern[str], ...], found: dict[int, float], floor: float = 0.0) -> None:
    for pat in patterns:
        for m in pat.finditer(text):
            groups = m.groupdict()
            last = m.end("b") if groups.get("b") else m.end("a")
            marker = bool(_MARKER_AFTER.match(text, last) or _MARKER_BEFORE.search(text, 0, m.start("a")))
            for g in ("a", "b"):
                if groups.get(g) is None:
                    continue
                v = _accept(text, m.start(g), m.end(g), marker, floor)
                if v is not None:
                    found.setdefault(m.start(g), v)


def _korean(text: str, found: dict[int, float]) -> None:
    for m in _KO_AMOUNT.finditer(text):
        if m.group("plain") is not None:
            if not m.group("won"):
                continue
            value = _num(m.group("plain"))
        else:
            groups = m.group("groups")
            if "억" in groups:  # market caps and turnover, not a share price
                continue
            if not m.group("won") and _KO_COUNT_AFTER.match(text, m.end()):
                continue
            value = sum(_num(n) * _KO_UNIT[u] for n, u in _KO_GROUP.findall(groups))
            if m.group("tail"):
                value += _num(m.group("tail"))
        if value > 0:
            found.setdefault(m.start(), round(value, 4))
    _scan(text, _KO_BARE, found, floor=100.0)


def extract_price_mentions(text: str, lang: str) -> list[float]:
    """Return price levels quoted in `text`, in reading order (Korean won, HK dollars, plain targets)."""
    if not text:
        return []
    found: dict[int, float] = {}
    if lang == "ko":
        _korean(text, found)
    elif lang == "zh":
        _scan(text, _ZH_PATTERNS, found)
        _scan(text, _EN_PATTERNS, found)
    elif lang == "en":
        _scan(text, _EN_PATTERNS, found)
    else:
        _korean(text, found)
        _scan(text, _ZH_PATTERNS, found)
        _scan(text, _EN_PATTERNS, found)
    return [found[k] for k in sorted(found)]
