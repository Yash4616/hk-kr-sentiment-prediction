import math

import numpy as np
import pandas as pd

from senti.nlp import calibrate as cb
from senti.nlp.ensemble import silver_score, train_silver
from senti.nlp.positioning import classify, cost_basis_mentions, crowd_positioning
from senti.signals.dossier import direction_vote, touch_probability
from senti.signals.narrative import narrative_items


def test_intent_and_trapped_classification():
    assert classify("오늘 풀매수 했습니다", "ko") == (1, False)
    assert classify("결국 손절했다", "ko") == (-1, False)
    assert classify("평단 15만 물렸다", "ko")[1] is True
    assert classify("今日上車騰訊", "zh") == (1, False)
    assert classify("落車走人", "zh") == (-1, False)
    assert classify("坐艇三個月", "zh")[1] is True
    assert classify("買定離手? 落車定上車", "zh")[0] == 0          # both directions: no call


def test_cost_basis_parsing():
    assert cost_basis_mentions("평단가 159,500원에 매수", "ko") == [159500.0]
    assert cost_basis_mentions("평단 15만 물렸다", "ko") == [150000.0]
    assert cost_basis_mentions("成本420 坐艇", "zh") == [420.0]
    assert cost_basis_mentions("均價 85.5", "zh") == [85.5]
    assert cost_basis_mentions("오늘 날씨 좋다", "ko") == []


def test_crowd_positioning_weighted_median_and_filter():
    posts = pd.DataFrame({
        "text_clean": ["평단 10만 물렸다", "평단 12만", "평단 11만 손절", "평단 900만 오타", "풀매수 갑니다"],
        "lang": ["ko"] * 5, "w": [1.0, 1.0, 1.0, 1.0, 2.0],
    })
    c = crowd_positioning(posts, price=110_000)
    assert c["cost_basis"] == 110_000 and c["cost_basis_n"] == 3        # 9,000,000 is dropped as implausible
    assert c["pnl_pct"] == 0.0
    assert c["net_intent"] > 0 and abs(c["trapped_share"] - 0.2) < 1e-9


def test_crowd_positioning_empty():
    c = crowd_positioning(pd.DataFrame(columns=["text_clean", "lang", "w"]), 100.0)
    assert c["intent_posts"] == 0 and math.isnan(c["net_intent"])


def test_direction_vote_needs_margin():
    label, votes, detail = direction_vote({"Social mood": 0.3, "News tone": 0.2, "Next-hour model": 0.01, "Price trend, 5 sessions": -0.02})
    assert label == "Bullish" and len(votes) == 4 and detail.startswith("3 bullish")
    assert direction_vote({"Social mood": 0.3, "News tone": -0.2})[0] == "Neutral"
    assert direction_vote({"Social mood": float("nan")})[0] == "Neutral"


def test_touch_probability_properties():
    assert touch_probability(100, 100, 0.02) == 1.0
    near, far = touch_probability(100, 101, 0.02), touch_probability(100, 110, 0.02)
    assert 0 < far < near < 1
    assert touch_probability(100, 110, 0.02, 5) > far                  # more time, more chance
    assert math.isnan(touch_probability(100, 110, float("nan")))


def test_combiner_apply_matches_sklearn_and_bounds():
    rng = np.random.default_rng(0)
    n = 120
    comp = pd.DataFrame({"m_social": rng.normal(size=n), "m_lang": rng.normal(size=n), "sent_lexicon": rng.normal(size=n),
                         "lex_hits": rng.integers(0, 2, n), "lang": rng.choice(["ko", "zh", "en"], n)})
    y = np.sign(comp["m_social"] + comp["sent_lexicon"]).astype(int).to_numpy()
    params = cb.fit(comp, y)
    s, conf = cb.apply(comp, params)
    m = cb._model().fit(cb.design(comp), y)
    p = m.predict_proba(cb.design(comp))
    ci = list(m.classes_)
    assert np.allclose(s, p[:, ci.index(1)] - p[:, ci.index(-1)], atol=1e-6)
    assert (np.abs(s) <= 1).all() and ((conf > 0) & (conf <= 1)).all()


def test_weak_supervision_learns_context():
    pos = [f"떡상 가즈아 {i} 반도체 호황" for i in range(200)]
    neg = [f"떡락 손절 {i} 공매도 폭탄" for i in range(200)]
    neu = [f"오늘 점심 {i} 날씨 맑음" for i in range(200)]
    texts = pd.Series(pos + neg + neu)
    lex = np.array([1.0] * 200 + [-1.0] * 200 + [0.0] * 200)
    hits = np.array([2] * 400 + [0] * 200)
    vec, clf, n = train_silver(texts, lex, hits)
    assert n == 600
    s = silver_score(vec, clf, pd.Series(["반도체 호황", "공매도 폭탄"]))    # no lexicon words: context only
    assert s[0] > 0 > s[1]


def test_narrative_items_cover_brief_fields():
    r = {"currency": "KRW", "mentions": 100, "mentions_24h": 30, "sent_social": -0.2, "sent_news": 0.3, "news_count": 5,
         "bull_ratio": 0.3, "sent_delta_24h": 0.1, "price": 100_000.0, "pred_ret_pct": 0.1, "p_up": 0.5,
         "pred_day_ret_pct": 1.0, "validated_edge": False, "direction": "Neutral", "direction_detail": "1 bullish, 1 bearish",
         "crowd_net_intent": -0.4, "crowd_intent_posts": 20, "crowd_trapped_share": 0.05, "crowd_cost_basis": 110_000.0,
         "crowd_cost_basis_n": 5, "crowd_pnl_pct": -9.1, "sent_holders": -0.3, "holder_posts": 12}
    sup = [{"price": 98_000.0, "sources": ["pivot"], "p_touch_1d": 0.4}]
    res = [{"price": 103_000.0, "sources": ["crowd"], "p_touch_1d": 0.2}]
    items = dict(narrative_items(r, sup, res, 10))
    assert set(items) == {"Buzz", "Mood", "Positioning", "Crowd cost", "Levels", "Direction", "Forecast"}
    assert "under water" in items["Crowd cost"] and "divergence" in items["Mood"] and "not traded" in items["Forecast"]
