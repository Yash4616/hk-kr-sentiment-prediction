"""Learned sentiment combiner, fitted on the hand-labelled posts in data/labels/gold.csv.

Inputs per post ("components"): the multilingual model score, a language-specific finance
model score (Korean / Chinese, 0 for other languages), the slang-lexicon score, whether the
lexicon matched anything, and the language. A multinomial logistic regression maps them to
bearish / neutral / bullish. The final sentiment is P(bullish) - P(bearish).

Accuracy is measured with repeated stratified cross-validation, against every single
component and the majority-class rate. The combiner has to earn its place: per exchange the
final scorer is whichever of the combiner (cross-validated) and the single components scores
best on the labels (``select``). The single components have no parameters fitted on the labels,
so their accuracy there is already out of sample.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold

from senti.config import DATA, ROOT

GOLD = DATA / "labels" / "gold.csv"
COMBINER = ROOT / "config" / "sentiment_combiner.json"
FEATURES = ["m_social", "m_lang", "lex", "lex_hit", "is_ko", "is_zh"]


def design(df: pd.DataFrame) -> np.ndarray:
    """Component columns -> feature matrix (missing components count as 0)."""
    X = pd.DataFrame({
        "m_social": df["m_social"] if "m_social" in df else 0.0,
        "m_lang": df["m_lang"] if "m_lang" in df else 0.0,
        "lex": df["sent_lexicon"],
        "lex_hit": (df["lex_hits"] > 0).astype(float),
        "is_ko": (df["lang"] == "ko").astype(float),
        "is_zh": (df["lang"] == "zh").astype(float),
    })
    return X[FEATURES].astype(float).fillna(0.0).to_numpy()


def _cls(x: np.ndarray, thr: float = 0.1) -> np.ndarray:
    return np.where(x > thr, 1, np.where(x < -thr, -1, 0))


def _model(C: float = 1.0) -> LogisticRegression:
    return LogisticRegression(C=C, max_iter=2000, class_weight="balanced")


COMPONENT_COL = {"model_multilingual": "m_social", "weak_supervision": "m_lang", "lexicon": "sent_lexicon"}


def cross_validate(comp: pd.DataFrame, labels: np.ndarray, groups: pd.Series, n_splits: int = 5, n_repeats: int = 20,
                   seed: int = 0, weights: np.ndarray | None = None) -> dict:
    """Out-of-fold accuracy (overall and per exchange) of the combiner and of each single component."""
    X = design(comp)
    rs = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    hits = np.zeros(len(labels))
    counts = np.zeros(len(labels))
    for tr, te in rs.split(X, labels):
        m = _model().fit(X[tr], labels[tr])
        hits[te] += (m.predict(X[te]) == labels[te])
        counts[te] += 1
    oof = hits / counts
    singles = {k: _cls(comp[c].fillna(0).to_numpy()) for k, c in COMPONENT_COL.items()
               if c in comp and comp[c].fillna(0).abs().sum() > 0}
    w_all = np.ones(len(labels)) if weights is None else np.asarray(weights, dtype=float)
    out = {}
    for ex in sorted(groups.unique()):
        mk = (groups == ex).to_numpy()
        y, w = labels[mk], w_all[mk]
        res = {"n": int(mk.sum()), "acc_combiner_cv": float(oof[mk].mean()),
               "acc_majority": float(pd.Series(y).value_counts(normalize=True).iloc[0])}
        hits_by = {"combiner": oof[mk]}
        for k, v in singles.items():
            res[f"acc_{k}"] = float((v[mk] == y).mean())
            hits_by[k] = (v[mk] == y).astype(float)
        if weights is not None and w.sum() > 0:
            # accuracy re-weighted so each labelled source counts by its share of the scored posts
            res["acc_weighted"] = {k: float((h * w).sum() / w.sum()) for k, h in hits_by.items()}
        out[ex] = res
    out["all"] = {"n": int(len(labels)), "acc_combiner_cv": float(oof.mean()),
                  "acc_majority": float(pd.Series(labels).value_counts(normalize=True).iloc[0])}
    return out


def select(report_ex: dict) -> str:
    """The scorer with the best label accuracy for one exchange: "combiner" or a component name."""
    cands = {"combiner": report_ex.get("acc_combiner_cv", -1.0)}
    cands.update({k: report_ex[f"acc_{k}"] for k in COMPONENT_COL if f"acc_{k}" in report_ex})
    return max(cands, key=lambda k: (cands[k], k == "combiner"))


def fit(comp: pd.DataFrame, labels: np.ndarray) -> dict:
    m = _model().fit(design(comp), labels)
    return {"features": FEATURES, "classes": [int(c) for c in m.classes_],
            "coef": m.coef_.tolist(), "intercept": m.intercept_.tolist()}


def save(params: dict, path: Path = COMBINER) -> None:
    path.write_text(json.dumps(params, indent=1))


def load(path: Path = COMBINER) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def apply(comp: pd.DataFrame, params: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return (P(bullish) - P(bearish), max class probability)."""
    X = design(comp)
    z = X @ np.asarray(params["coef"]).T + np.asarray(params["intercept"])
    if z.shape[1] == 1:                      # binary fit: one logit for the second class
        p1 = 1 / (1 + np.exp(-z[:, 0]))
        p = np.column_stack([1 - p1, p1])
    else:
        z -= z.max(axis=1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=1, keepdims=True)
    cls = params["classes"]

    def col(c: int) -> np.ndarray:
        return p[:, cls.index(c)] if c in cls else np.zeros(len(p))

    return col(1) - col(-1), p.max(axis=1)
