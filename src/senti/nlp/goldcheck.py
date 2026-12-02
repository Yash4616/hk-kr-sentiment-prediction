"""Accuracy of model / lexicon / blended sentiment on hand-labelled posts (data/labels/gold_sample.csv)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from senti.config import DATA, PROCESSED, Settings
from senti.nlp.lang import detect_lang
from senti.nlp.sentiment import score_frame

GOLD = DATA / "labels" / "gold_sample.csv"


def _cls(x: np.ndarray, thr: float = 0.1) -> np.ndarray:
    return np.where(x > thr, 1, np.where(x < -thr, -1, 0))


def gold_check(settings: Settings) -> dict:
    g = pd.read_csv(GOLD, dtype={"ticker": str})
    g = g[g["label"].notna()].copy()
    g["lang"] = g["text_clean"].map(detect_lang)
    cfg = settings.raw["sentiment"]
    s = score_frame(g, "text_clean", "lang", cfg["social_model"], float(cfg["model_weight"]))
    out = {}
    for ex, grp in s.groupby("exchange"):
        y = grp["label"].astype(int).to_numpy()
        out[ex] = {
            "n": int(len(grp)),
            "acc_model": float((_cls(grp["sent_model"].to_numpy()) == y).mean()),
            "acc_lexicon": float((_cls(grp["sent_lexicon"].to_numpy()) == y).mean()),
            "acc_ensemble": float((_cls(grp["sent"].to_numpy()) == y).mean()),
            "acc_majority": float(pd.Series(y).value_counts(normalize=True).iloc[0]),
        }
    (PROCESSED / "sentiment_check.json").write_text(json.dumps(out, indent=1))
    return out
