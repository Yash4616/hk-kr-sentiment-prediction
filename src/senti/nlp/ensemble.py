"""Post sentiment: lexicon + multilingual model + weakly supervised classifier, combined by a learned layer.

1. Slang lexicon score (hand-built, never tuned on the hand labels).
2. Multilingual transformer score (P(pos) - P(neg)).
3. Weak supervision: for each exchange, posts the lexicon is confident about (|score| >= 0.45) and posts
   with no lexicon hit form noisy bullish / bearish / neutral labels. A character n-gram logistic
   regression trained on them learns context the lexicon misses (it works for Cantonese and Korean
   without a tokenizer). Hand-labelled posts are excluded from this training data.
4. A multinomial logistic regression combines the three, fitted on the hand-labelled posts and
   reported with repeated stratified cross-validation (see ``calibrate.py``).
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

from senti.config import PROCESSED
from senti.nlp import calibrate as cb
from senti.nlp.clean import clean
from senti.nlp.lang import detect_lang
from senti.nlp.lexicon import lexicon_score, load_lexicons
from senti.nlp.sentiment import model_scores

log = logging.getLogger(__name__)
SILVER_THR = 0.45


def _lexicon(texts: pd.Series, langs: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    lex = load_lexicons()
    r = [lexicon_score(t, l, lex) for t, l in zip(texts, langs)]
    return np.array([x[0] for x in r]), np.array([x[1] for x in r])


def _silver_model():
    return make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=3, max_features=200_000, sublinear_tf=True),
                         LogisticRegression(C=2.0, max_iter=3000, class_weight="balanced"))


def train_silver(texts: pd.Series, lex: np.ndarray, hits: np.ndarray, seed: int = 0, n_folds: int = 3):
    """Char n-gram classifier on lexicon-derived noisy labels.

    Returns (vectorizer, classifier, n_train, oof) where ``oof`` maps each training text (first 400
    chars) to its out-of-fold score, so the posts the classifier learned from are scored the same way
    as the labelled posts it never saw."""
    d = pd.DataFrame({"t": texts.str[:400].to_numpy(), "s": lex, "h": hits}).drop_duplicates("t")
    pos, neg = d[d["s"] >= SILVER_THR], d[d["s"] <= -SILVER_THR]
    neu_pool = d[d["h"] == 0]
    neu = neu_pool.sample(min(len(neu_pool), max(len(pos), len(neg))), random_state=seed)
    tr = pd.concat([pos.assign(y=1), neg.assign(y=-1), neu.assign(y=0)])
    if tr["y"].nunique() < 3 or len(tr) < 200:
        return None, None, len(tr), {}
    model = _silver_model().fit(tr["t"], tr["y"])
    proba = cross_val_predict(_silver_model(), tr["t"], tr["y"], method="predict_proba",
                              cv=StratifiedKFold(n_folds, shuffle=True, random_state=seed))
    c = sorted(tr["y"].unique())
    oof = dict(zip(tr["t"], proba[:, c.index(1)] - proba[:, c.index(-1)]))
    return model.steps[0][1], model.steps[1][1], len(tr), oof


def silver_score(vec, clf, texts: pd.Series) -> np.ndarray:
    if vec is None:
        return np.zeros(len(texts))
    p = clf.predict_proba(vec.transform(texts.str[:400]))
    c = list(clf.classes_)
    return p[:, c.index(1)] - p[:, c.index(-1)]


def _population_weights(gold: pd.DataFrame, scored: pd.DataFrame) -> np.ndarray:
    """Weight per labelled post = share of its (exchange, source) among scored posts / share among labels."""
    pop = scored.groupby(["exchange", "source"]).size()
    pop = pop / pop.groupby(level=0).transform("sum")
    lab = gold.groupby(["exchange", "source"]).size()
    lab = lab / lab.groupby(level=0).transform("sum")
    ratio = (pop.reindex(lab.index).fillna(0.0) / lab)
    return np.array([float(ratio.get((e, s_), 0.0)) for e, s_ in zip(gold["exchange"], gold["source"])])


def _labelled_share(gold: pd.DataFrame, scored: pd.DataFrame, ex: str) -> float:
    """Fraction of an exchange's scored posts that come from a source present in the labels."""
    srcs = set(gold.loc[gold["exchange"] == ex, "source"])
    sc = scored[scored["exchange"] == ex]
    return float(sc["source"].isin(srcs).mean()) if len(sc) else float("nan")


def score_social(prepared: pd.DataFrame, corpus: pd.DataFrame, gold: pd.DataFrame | None, cfg: dict,
                 use_model: bool = True, cache: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Score ``prepared`` posts (one row per post x ticker).

    ``corpus``: every scraped post (columns exchange, post_id, text), used for weak supervision.
    ``gold``: hand-labelled posts (exchange, post_id, text_clean, label) used to fit and check the combiner.
    Returns the scored frame and the accuracy report."""
    max_chars = int(cfg.get("max_chars", 240))
    df = prepared.copy()
    df["sent_lexicon"], df["lex_hits"] = _lexicon(df["text_clean"], df["lang"])
    gold = gold.copy() if gold is not None else None
    if gold is not None:
        gold["lang"] = gold["text_clean"].map(detect_lang)
        gold["sent_lexicon"], gold["lex_hits"] = _lexicon(gold["text_clean"], gold["lang"])

    # multilingual model
    if use_model:
        df["m_social"], df["model_conf"] = model_scores([t[:max_chars] for t in df["text_clean"]], cfg["social_model"],
                                                        batch_size=int(cfg.get("batch_size", 64)), cache=cache)
        if gold is not None:
            gold["m_social"], _ = model_scores([t[:max_chars] for t in gold["text_clean"]], cfg["social_model"], cache=cache)
    else:
        df["m_social"], df["model_conf"] = 0.0, np.nan
        if gold is not None:
            gold["m_social"] = 0.0

    # weak supervision, per exchange
    df["m_lang"] = 0.0
    if gold is not None:
        gold["m_lang"] = 0.0
    silver_n = {}
    gold_ids = set(gold["post_id"].astype(str)) if gold is not None else set()
    gold_txt = set(gold["text_clean"].str[:400]) if gold is not None else set()
    for ex in sorted(df["exchange"].unique()):
        c = corpus[(corpus["exchange"] == ex) & ~corpus["post_id"].astype(str).isin(gold_ids)]
        ct = c["text"].map(clean)
        ct = ct[~ct.str[:400].isin(gold_txt)]          # also drop re-posted copies of labelled texts
        cl = ct.map(detect_lang)
        lx, hx = _lexicon(ct, cl)
        vec, clf, n, oof = train_silver(ct, lx, hx)
        silver_n[ex] = n
        mk = df["exchange"] == ex
        sc = pd.Series(silver_score(vec, clf, df.loc[mk, "text_clean"]), index=df.index[mk])
        in_train = df.loc[mk, "text_clean"].str[:400].map(oof)
        df.loc[mk, "m_lang"] = in_train.fillna(sc).astype(float)
        if gold is not None:
            gk = gold["exchange"] == ex
            gold.loc[gk, "m_lang"] = silver_score(vec, clf, gold.loc[gk, "text_clean"])
        log.info("%s: weak-supervision classifier trained on %d posts", ex, n)

    # combiner, fitted on the hand labels and checked by cross-validation; the scorer actually used
    # per exchange is the best of the combiner and the single components on the labels
    report = {}
    if gold is not None and len(gold) >= 60 and use_model:
        y = gold["label"].astype(int).to_numpy()
        report = cb.cross_validate(gold, y, gold["exchange"], weights=_population_weights(gold, df))
        selected = {ex: cb.select(r) for ex, r in report.items() if ex != "all"}
        cb.save({**cb.fit(gold, y), "selected": selected})
        for ex in report:
            if ex in silver_n:
                report[ex]["weak_supervision_train_n"] = int(silver_n[ex])
            if ex in selected:
                report[ex]["selected"] = selected[ex]
                report[ex]["labelled_source_share"] = _labelled_share(gold, df, ex)
        (PROCESSED / "sentiment_check.json").write_text(json.dumps(report, indent=1))
    elif not use_model:
        log.warning("scoring without the transformer: the saved combiner is applied with m_social = 0 and not refitted")
    params = cb.load()
    if params:
        df["sent"], df["sent_conf"] = cb.apply(df, params)
        for ex, pick in (params.get("selected") or {}).items():
            col = cb.COMPONENT_COL.get(pick)
            mk = df["exchange"] == ex
            if col and mk.any():
                df.loc[mk, "sent"] = df.loc[mk, col].astype(float).clip(-1, 1)
                df.loc[mk, "sent_conf"] = df.loc[mk, "sent"].abs()
    else:   # no labels available: equal-weight average of the available signals
        df["sent"] = np.clip((df["m_social"] + df["m_lang"] + df["sent_lexicon"]) / 3, -1, 1)
        df["sent_conf"] = np.abs(df["sent"])
    df["sent_model"] = df["m_social"]
    return df, report
