"""Text cleaning: markup, links and width normalisation."""
from __future__ import annotations

import html
import re
import unicodedata

_TAG = re.compile(r"</?[A-Za-z][^>]*>|<!--.*?-->", re.S)
_URL = re.compile(r"(?:https?://|www\.|t\.me/)\S+", re.I)
_ZERO_WIDTH = re.compile("[​-‏‪-‮⁠-⁤﻿­]")
_SPACE = re.compile(r"\s+")


def clean(text: str) -> str:
    """Unescape entities, drop tags, links and zero-width chars, NFKC-normalise, collapse spaces."""
    if not text:
        return ""
    text = html.unescape(text)
    text = _TAG.sub(" ", text)
    text = _ZERO_WIDTH.sub("", text)
    text = unicodedata.normalize("NFKC", text)
    text = _URL.sub(" ", text)
    return _SPACE.sub(" ", text).strip()
