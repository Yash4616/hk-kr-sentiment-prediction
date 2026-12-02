"""Script-based language identification: Hangul vs CJK ideographs vs Latin."""
from __future__ import annotations

# One ideograph or syllable carries about a word; a Latin letter carries a fraction of one.
_LATIN_WEIGHT = 0.3


def _is_hangul(o: int) -> bool:
    return 0xAC00 <= o <= 0xD7A3 or 0x1100 <= o <= 0x11FF or 0x3130 <= o <= 0x318F or 0xA960 <= o <= 0xA97F or 0xD7B0 <= o <= 0xD7FF


def _is_cjk(o: int) -> bool:
    return 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF or 0xF900 <= o <= 0xFAFF


def _is_latin(o: int) -> bool:
    return 0x41 <= o <= 0x5A or 0x61 <= o <= 0x7A or (0xC0 <= o <= 0x24F and o not in (0xD7, 0xF7))


def detect_lang(text: str) -> str:
    """Return "zh", "ko", "en" or "other" from the dominant script; "other" when no letters."""
    ko = zh = lat = 0
    for ch in text:
        o = ord(ch)
        if _is_hangul(o):
            ko += 1
        elif _is_cjk(o):
            zh += 1
        elif _is_latin(o):
            lat += 1
    if not (ko or zh or lat):
        return "other"
    scores = (("ko", float(ko)), ("zh", float(zh)), ("en", lat * _LATIN_WEIGHT))
    return max(scores, key=lambda kv: kv[1])[0]
