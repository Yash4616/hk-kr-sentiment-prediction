"""Slang lexicon scorer with negation handling for zh (incl. Cantonese), ko and en."""
from __future__ import annotations

import math
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from senti.config import ROOT

LEXICON_DIR = ROOT / "config" / "lexicons"
LANGS = ("zh", "ko", "en")

EMOJI: dict[str, float] = {
    "🚀": 1.0, "📈": 1.0, "💰": 0.8, "🔥": 0.8,
    "📉": -1.0, "💀": -1.0, "😭": -0.8, "🩸": -1.0,
}

_EN_SUFFIX = r"(?:s|es|ed|d|ing)?"
_ZH_NEGATORS = "唔不冇沒没未別别"
# Words that contain a negator character but do not negate.
_ZH_NOT_NEGATION = re.compile(
    "不過|不过|不斷|不断|不停|不論|不论|不管|不但|不僅|不仅|不單|不单|不只|不光|不錯|不错|"
    "特別|特别|分別|分别|區別|区别|個別|个别|差別|差别|類別|类别|道別|告別|未來|未来|唔該|唔该"
)
_CLAUSE_BREAK = re.compile(r"[，。！？!?,.;；\n]")
_KO_NEG_BEFORE = re.compile(r"(?<![가-힣])(?:안|못)\s?$")
_EN_NEG_WORDS = {"not", "no", "never", "cannot", "without"}
_EN_TOKEN = re.compile(r"[a-z]+(?:['’][a-z]+)?")


def load_lexicons(dir: Path | None = None) -> dict[str, dict[str, dict[str, float]]]:  # noqa: A002
    """Load `{lang: {"positive": {term: w}, "negative": {term: w}}}` from the lexicon folder."""
    base = Path(dir) if dir else LEXICON_DIR
    out: dict[str, dict[str, dict[str, float]]] = {}
    for lang in LANGS:
        path = base / f"{lang}.yaml"
        if not path.exists():
            continue
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        out[lang] = {
            side: {str(k): float(v) for k, v in (raw.get(side) or {}).items()}
            for side in ("positive", "negative")
        }
    return out


@lru_cache(maxsize=1)
def _default_lexicons() -> dict[str, dict[str, dict[str, float]]]:
    return load_lexicons()


_EMPTY: dict[str, dict[str, float]] = {}
_COMPILED: dict[tuple[int, str], tuple[Any, re.Pattern[str], dict[str, float]]] = {}


def _compiled(lang: str, lex: dict) -> tuple[re.Pattern[str], dict[str, float]]:
    """Build (and cache per lexicon object) the longest-first matcher and signed weights."""
    entry = lex.get(lang) or _EMPTY
    key = (id(entry), lang)
    hit = _COMPILED.get(key)
    if hit is not None and hit[0] is entry:
        return hit[1], hit[2]
    weights: dict[str, float] = {k.lower(): float(v) for k, v in (entry.get("positive") or {}).items()}
    weights.update({k.lower(): -float(v) for k, v in (entry.get("negative") or {}).items()})
    weights.update(EMOJI)
    ordered = sorted(weights, key=len, reverse=True)
    if lang == "en":
        words = [t for t in ordered if t.isascii()]
        rest = [t for t in ordered if not t.isascii()]
        word_alt = "|".join(re.escape(t).replace(r"\ ", r"\s+") for t in words)
        parts = [rf"(?<![a-z0-9])(?P<w>{word_alt}){_EN_SUFFIX}(?![a-z0-9])"] if words else []
        if rest:
            parts.append("(?P<e>" + "|".join(re.escape(t) for t in rest) + ")")
        pattern = re.compile("|".join(parts))
    else:
        pieces = []
        for t in ordered:
            piece = re.escape(t)
            if t[0].isascii() and t[0].isalnum():
                piece = rf"(?<![a-z0-9]){piece}"
            if t[-1].isascii() and t[-1].isalnum():
                piece = rf"{piece}(?![a-z0-9])"
            pieces.append(piece)
        pattern = re.compile("(?P<w>" + "|".join(pieces) + ")")
    _COMPILED[key] = (entry, pattern, weights)
    return pattern, weights


def _negated(text: str, start: int, end: int, lang: str) -> bool:
    """True when an odd number of negators scope over the term at text[start:end]."""
    if lang == "zh":
        ctx = _CLAUSE_BREAK.split(text[max(0, start - 6):start])[-1]
        window = _ZH_NOT_NEGATION.sub("", ctx)[-3:]
        return sum(window.count(c) for c in _ZH_NEGATORS) % 2 == 1
    if lang == "ko":
        if _KO_NEG_BEFORE.search(text, max(0, start - 3), start):
            return True
        after = re.match(r"[^.,!?\n]{0,5}", text[end:]).group(0)
        return "않" in after or "없" in after
    if lang == "en":
        ctx = re.split(r"[.!?;\n]", text[max(0, start - 40):start])[-1]
        tokens = _EN_TOKEN.findall(ctx)[-3:]
        return any(t in _EN_NEG_WORDS or t.endswith(("n't", "n’t")) for t in tokens)
    return False


def lexicon_score(text: str, lang: str, lex: dict | None = None) -> tuple[float, int]:
    """Return (score in [-1, 1], hit count); score = tanh(sum of signed weights / 2)."""
    if not text:
        return 0.0, 0
    lex = lex if lex is not None else _default_lexicons()
    pattern, weights = _compiled(lang, lex)
    t = unicodedata.normalize("NFKC", text).lower()
    total, hits = 0.0, 0
    for m in pattern.finditer(t):
        name = "w" if m.groupdict().get("w") is not None else "e"
        start, end = m.span(name)
        w = weights[" ".join(m.group(name).split())]
        total += -w if _negated(t, start, end, lang) else w
        hits += 1
    if hits == 0:
        return 0.0, 0
    return math.tanh(total / 2.0) + 0.0, hits
