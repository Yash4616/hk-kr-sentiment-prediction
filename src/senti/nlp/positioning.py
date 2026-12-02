"""What retail says it is *doing*, not just how it feels: buy/sell intent, trapped holders, cost basis.

- Intent: posts announcing buying (매수, 풀매수, 줍줍, 上車, 入貨, 加注) vs selling or exiting (매도, 손절,
  익절, 落車, 走貨, 沽). Net intent in [-1, 1] = (buy - sell) / (buy + sell), engagement-weighted.
- Trapped: posts from holders stuck in a losing position (물렸다, 물림, 존버, 坐艇, 被套, 套牢, 接火棒).
- Cost basis: average entry prices people quote (평단 15만, 평단가 159,500원, 成本 420, 均價 85.5). The
  engagement-weighted median is the crowd's "pain line"; comparing it with the price shows how far
  retail is under or above water.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

BUY = {
    "ko": ["풀매수", "추매", "물타기", "줍줍", "매수했", "매수함", "매수완료", "샀다", "샀어", "샀습니다", "사버렸", "진입", "불타기", "담았", "담음"],
    "zh": ["上車", "上车", "入貨", "入货", "加注", "加倉", "加仓", "買入", "买入", "掃貨", "扫货", "撈底", "捞底", "抄底", "收貨", "建倉", "建仓", "補倉", "补仓", "溝貨"],
}
SELL = {
    "ko": ["손절", "익절", "전량매도", "매도했", "매도함", "팔았", "던졌", "탈출", "정리했", "청산", "빠져나"],
    "zh": ["落車", "落车", "走貨", "走货", "沽出", "沽晒", "清倉", "清仓", "止蝕", "止损", "止損", "減倉", "减仓", "割肉", "出貨", "出货", "賣出", "卖出"],
}
TRAPPED = {
    "ko": ["물렸", "물림", "존버", "구조대", "본전", "탈출각", "손실", "마이너스", "-30%", "-40%", "-50%"],
    "zh": ["坐艇", "被套", "套牢", "接火棒", "蝕", "蚀", "輸錢", "输钱", "揸到燶", "坐監", "坐监", "回本"],
}
_KO_COST = re.compile(r"(?:평단가?|평균\s*단가|매수가|평균가)\s*[:은는이가]?\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s*(만)?\s*(원)?")
_ZH_COST = re.compile(r"(?:成本價?|成本价|均價|均价|平均價|平均价|入貨價|入货价|買入價|买入价|入場價|入场价)\s*[:：在係系是]?\s*\$?\s*([0-9]+(?:\.[0-9]+)?)")


def _has(text: str, terms: list[str]) -> bool:
    return any(t in text for t in terms)


def classify(text: str, lang: str) -> tuple[int, bool]:
    """(intent: +1 buy, -1 sell, 0 none or both, trapped holder?)"""
    k = "ko" if lang == "ko" else "zh"
    b, s = _has(text, BUY[k]), _has(text, SELL[k])
    return (1 if b and not s else -1 if s and not b else 0), _has(text, TRAPPED[k])


def cost_basis_mentions(text: str, lang: str) -> list[float]:
    out = []
    if lang == "ko":
        for m in _KO_COST.finditer(text):
            v = float(m.group(1).replace(",", ""))
            out.append(v * 10_000 if m.group(2) else v)
    else:
        for m in _ZH_COST.finditer(text):
            out.append(float(m.group(1)))
    return out


def crowd_positioning(posts: pd.DataFrame, price: float) -> dict:
    """posts: text_clean, lang, w (engagement weight). Returns the crowd positioning summary for one ticker."""
    if posts.empty:
        return {"intent_posts": 0, "net_intent": np.nan, "buy_share": np.nan, "trapped_share": np.nan,
                "cost_basis": np.nan, "cost_basis_n": 0, "pnl_pct": np.nan}
    res = [classify(t, l) for t, l in zip(posts["text_clean"], posts["lang"])]
    intent = np.array([r[0] for r in res])
    trapped = np.array([r[1] for r in res])
    w = posts["w"].to_numpy(dtype=float)
    bw, sw = w[intent == 1].sum(), w[intent == -1].sum()
    costs, cw = [], []
    for t, l, wi in zip(posts["text_clean"], posts["lang"], w):
        for v in cost_basis_mentions(t, l):
            if 0.5 * price <= v <= 1.5 * price:      # drop typos and other stocks' prices
                costs.append(v)
                cw.append(wi)
    cb = _weighted_median(np.array(costs), np.array(cw)) if costs else np.nan
    return {
        "intent_posts": int((intent != 0).sum()),
        "net_intent": float((bw - sw) / (bw + sw)) if bw + sw > 0 else np.nan,
        "buy_share": float(bw / (bw + sw)) if bw + sw > 0 else np.nan,
        "trapped_share": float(trapped.mean()),
        "cost_basis": float(cb) if cb == cb else np.nan,
        "cost_basis_n": len(costs),
        "pnl_pct": float((price / cb - 1) * 100) if cb == cb and cb > 0 else np.nan,
    }


def _weighted_median(v: np.ndarray, w: np.ndarray) -> float:
    o = np.argsort(v)
    v, w = v[o], w[o]
    c = np.cumsum(w)
    return float(v[np.searchsorted(c, c[-1] / 2)])
