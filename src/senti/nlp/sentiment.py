"""Sentiment ensemble: transformer model + retail-slang lexicon.

Social posts (Chinese/Cantonese/Korean) use a multilingual sentiment model; English
news uses a finance model. Every text gets ``sent_model = P(pos) - P(neg)`` and the
lexicon score; the final ``sent`` blends them (lexicon only where the model is off).
"""
from __future__ import annotations

import logging
import os

import numpy as np
import pandas as pd

from senti.nlp.lexicon import lexicon_score, load_lexicons

log = logging.getLogger(__name__)
_CACHE: dict = {}

# Hugging Face commits of the models used for the published run, so a re-run downloads the same weights
REVISIONS = {
    "cardiffnlp/twitter-xlm-roberta-base-sentiment": "f2f1202b1bdeb07342385c3f807f9c07cd8f5cf8",
    "ProsusAI/finbert": "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031",
    "yiyanghkust/finbert-tone-chinese": "e91b1a3af10e1e8c9c03429d3cd7d5e9a1c8000d",
    "snunlp/KR-FinBert-SC": "f8586286cc3161fb648e9fee09a456069fd846d0",
}


def _load(model_name: str):
    if model_name not in _CACHE:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch.set_num_threads(max(1, (os.cpu_count() or 2)))
        rev = REVISIONS.get(model_name)
        tok = AutoTokenizer.from_pretrained(model_name, revision=rev)
        mdl = AutoModelForSequenceClassification.from_pretrained(model_name, revision=rev).eval()
        labels = {i: str(l).lower() for i, l in mdl.config.id2label.items()}
        pos = next((i for i, l in labels.items() if "pos" in l), 2)
        neg = next((i for i, l in labels.items() if "neg" in l), 0)
        _CACHE[model_name] = (tok, mdl, pos, neg)
    return _CACHE[model_name]


def model_scores(texts: list[str], model_name: str, batch_size: int = 64, max_len: int = 96,
                 cache: dict[str, tuple[float, float]] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return (P(pos) - P(neg), max class probability) for each text. Identical texts are scored once;
    texts already in ``cache`` (from an earlier run with the same model) are not scored again."""
    import torch

    if not texts:
        return np.array([]), np.array([])
    out: dict[str, tuple[float, float]] = {t: cache[t] for t in set(texts) if cache and t in cache}
    # unique unscored texts, shortest first, so each batch pads to a similar length
    uniq = sorted((t for t in dict.fromkeys(texts) if t not in out), key=len)
    if uniq:
        tok, mdl, pos, neg = _load(model_name)
    log.info("%s: %d cached, %d to score", model_name, len(out), len(uniq))
    with torch.inference_mode():
        for i in range(0, len(uniq), batch_size):
            batch = uniq[i:i + batch_size]
            enc = tok(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            probs = torch.softmax(mdl(**enc).logits, dim=-1).numpy()
            for t, p in zip(batch, probs):
                out[t] = (float(p[pos] - p[neg]), float(p.max()))
            if (i // batch_size) % 20 == 0:
                log.info("%s: scored %d/%d", model_name, min(i + batch_size, len(uniq)), len(uniq))
    s = np.array([out[t][0] for t in texts])
    c = np.array([out[t][1] for t in texts])
    return s, c


def blend(model: np.ndarray, lex: np.ndarray, hits: np.ndarray, w: float) -> np.ndarray:
    """Weighted blend where the lexicon found something, otherwise the model alone."""
    model = np.nan_to_num(model, nan=0.0)
    out = np.where(hits > 0, w * model + (1 - w) * lex, model)
    return np.clip(out, -1, 1)


def score_frame(df: pd.DataFrame, text_col: str, lang_col: str, model_name: str | None, w: float, max_chars: int = 400, batch_size: int = 32,
                cache: dict | None = None) -> pd.DataFrame:
    df = df.copy()
    lex = load_lexicons()
    lex_res = [lexicon_score(t, l, lex) for t, l in zip(df[text_col], df[lang_col])]
    df["sent_lexicon"] = [r[0] for r in lex_res]
    df["lex_hits"] = [r[1] for r in lex_res]
    if model_name:
        s, c = model_scores([t[:max_chars] for t in df[text_col]], model_name, batch_size=batch_size, cache=cache)
        df["sent_model"], df["model_conf"] = s, c
        df["sent"] = blend(df["sent_model"].to_numpy(), df["sent_lexicon"].to_numpy(), df["lex_hits"].to_numpy(), w)
    else:
        df["sent_model"], df["model_conf"] = np.nan, np.nan
        df["sent"] = df["sent_lexicon"]
    df["sent_conf"] = np.clip(np.abs(df["sent"]) * 0.5 + np.nan_to_num(df["model_conf"], nan=0.5) * 0.5, 0, 1)
    return df


def cache_from(scored: pd.DataFrame, max_chars: int) -> dict[str, tuple[float, float]]:
    """Model scores of an earlier scoring run, keyed like ``model_scores`` keys its texts."""
    ok = scored.dropna(subset=["sent_model"])
    return {t[:max_chars]: (float(s), float(c)) for t, s, c in zip(ok["text_clean"], ok["sent_model"], ok["model_conf"])}


def score_news(news: pd.DataFrame, cfg: dict, use_model: bool = True) -> pd.DataFrame:
    """English items go through the finance model, native-language ones through the social model."""
    if news.empty:
        return news.assign(sent=pd.Series(dtype=float))
    news = news.copy()
    news["text_for_sent"] = (news["title"].fillna("") + ". " + news["text"].fillna("").str[:300]).str.strip()
    parts = []
    news_models = cfg["news_models"]
    for lang, grp in news.groupby("lang"):
        model = None
        if use_model:
            model = news_models.get(lang) or cfg["social_model"]
        parts.append(score_frame(grp, "text_for_sent", "lang", model, float(cfg["model_weight"])))
    return pd.concat(parts).sort_index()
