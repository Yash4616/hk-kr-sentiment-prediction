"""Scored posts + news -> per (symbol, 60m bar) sentiment features, joined with technicals.

Every post is assigned to the first bar that closes strictly after it (``assign_bar``),
so the features of bar n only use information published before bar n's close.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from senti.timeutils import assign_bar

HALFLIFE_BARS = 6          # social sentiment decay (~1 trading day of 60m bars)
NEWS_HALFLIFE_H = 24.0
NEWS_LOOKBACK_H = 72.0

# model features are source-agnostic, so their meaning never depends on the order of sources in
# the config; per-source columns (sent_decay_<source>, mentions_<source>) are kept for analysis
SOCIAL_FEATS = ["sent_decay", "sent_bar", "mention_z", "bull_ratio", "disagreement", "sent_delta",
                "hype_no_move", "has_social"]
NEWS_FEATS = ["news_sent_decay", "news_count_72h", "social_news_gap"]


def engagement_weight(df: pd.DataFrame) -> pd.Series:
    """(1 + log1p(likes + 2*reposts + 0.01*views)) * (1 + 0.1*log1p(followers))."""
    eng = df["likes"].fillna(0).clip(lower=0) + 2 * df["reposts"].fillna(0) + 0.01 * df["views"].fillna(0)
    return (1 + np.log1p(eng)) * (1 + 0.1 * np.log1p(df["author_followers"].fillna(0)))


def _bar_aggregates(p: pd.DataFrame) -> pd.DataFrame:
    g = p.groupby("bar_close")
    out = pd.DataFrame({
        "mentions": g.size(),
        "w_sum": g["w"].sum(),
        "ws_sum": g.apply(lambda x: (x["w"] * x["sent"]).sum(), include_groups=False),
        "pos": g["sent"].apply(lambda s: (s > 0.1).sum()),
        "neg": g["sent"].apply(lambda s: (s < -0.1).sum()),
        "disagreement": g["sent"].std(),
    })
    return out


def _decay(num: pd.Series, den: pd.Series, halflife: float) -> pd.Series:
    n = num.ewm(halflife=halflife, adjust=False).mean()
    d = den.ewm(halflife=halflife, adjust=False).mean()
    return (n / d.replace(0, np.nan))


def social_features(bars: pd.DataFrame, posts: pd.DataFrame, sources: list[str], window_start: pd.Timestamp | None = None) -> pd.DataFrame:
    """Features for ONE symbol. ``bars`` sorted by close_utc; ``posts`` already filtered to that symbol.

    Bars before ``window_start`` (no social data was collected for them) are excluded from the
    mention z-score baseline, so "abnormal buzz" is measured against the scraped window only."""
    f = pd.DataFrame(index=pd.DatetimeIndex(bars["close_utc"], name="close_utc"))
    p = posts[~posts["is_spam"] & ~posts["is_dup"]].copy()
    p["w"] = engagement_weight(p)
    p["bar_close"] = assign_bar(p["ts_utc"], bars["close_utc"])
    p = p.dropna(subset=["bar_close"])

    agg = _bar_aggregates(p).reindex(f.index) if not p.empty else pd.DataFrame(index=f.index, columns=["mentions", "w_sum", "ws_sum", "pos", "neg", "disagreement"], dtype=float)
    agg = agg.fillna({"mentions": 0, "w_sum": 0, "ws_sum": 0, "pos": 0, "neg": 0})
    f["mentions"] = agg["mentions"].astype(float)
    f["has_social"] = (f["mentions"] > 0).astype(float)
    f["sent_bar"] = (agg["ws_sum"] / agg["w_sum"].replace(0, np.nan)).fillna(0.0)
    f["sent_decay"] = _decay(agg["ws_sum"], agg["w_sum"], HALFLIFE_BARS).fillna(0.0)
    pn = agg["pos"] + agg["neg"]
    f["bull_ratio"] = (agg["pos"].ewm(halflife=HALFLIFE_BARS, adjust=False).mean()
                       / pn.ewm(halflife=HALFLIFE_BARS, adjust=False).mean().replace(0, np.nan)).fillna(0.5)
    f["disagreement"] = agg["disagreement"].fillna(0.0)
    lm = np.log1p(f["mentions"])
    if window_start is not None:
        lm = lm.where(f.index >= window_start)
    mu = lm.expanding(min_periods=6).mean()
    sd = lm.expanding(min_periods=6).std().replace(0, np.nan)
    f["mention_z"] = ((lm - mu) / sd).fillna(0.0)
    f["sent_delta"] = (f["sent_decay"] - f["sent_decay"].shift(HALFLIFE_BARS)).fillna(0.0)
    for src in sources:
        ps = p[p["source"] == src]
        a = _bar_aggregates(ps).reindex(f.index).fillna(0) if not ps.empty else pd.DataFrame({"ws_sum": 0.0, "w_sum": 0.0}, index=f.index)
        f[f"sent_decay_{src}"] = _decay(a["ws_sum"], a["w_sum"], HALFLIFE_BARS).fillna(0.0)
        f[f"mentions_{src}"] = a.get("mentions", pd.Series(0.0, index=f.index)).astype(float)
    return f.reset_index()


def news_features(closes: pd.Series, news: pd.DataFrame) -> pd.DataFrame:
    """Recency-weighted news sentiment using only items published before each bar close."""
    rows = []
    news_h = (pd.to_datetime(news["ts_utc"], utc=True).dt.as_unit("ns").astype("int64") / 3.6e12).to_numpy() if not news.empty else np.array([])
    sent = news["sent"].to_numpy(dtype=float) if not news.empty else np.array([])
    for c in pd.to_datetime(pd.Series(closes), utc=True):
        if len(news_h):
            age_h = c.value / 3.6e12 - news_h
            m = (age_h > 0) & (age_h <= NEWS_LOOKBACK_H)
            w = np.exp(-np.log(2) * age_h[m] / NEWS_HALFLIFE_H)
            val = float((w * sent[m]).sum() / w.sum()) if m.any() else 0.0
            cnt = int(m.sum())
        else:
            val, cnt = 0.0, 0
        rows.append((c, val, cnt))
    return pd.DataFrame(rows, columns=["close_utc", "news_sent_decay", "news_count_72h"])


def build_bar_features(bars: pd.DataFrame, posts: pd.DataFrame, news: pd.DataFrame, exchanges: dict,
                       window_start: pd.Timestamp | None = None) -> pd.DataFrame:
    """bars: 60m bars WITH technicals for all symbols. Returns one row per (symbol, bar) incl. target."""
    out = []
    for sym, b in bars.groupby("symbol"):
        b = b.sort_values("close_utc").reset_index(drop=True)
        ex = b["exchange"].iloc[0]
        sf = social_features(b, posts[posts["ticker"] == sym], exchanges[ex].sources, window_start)
        nf = news_features(b["close_utc"], news[news["symbol"] == sym] if not news.empty else news)
        f = b.merge(sf, on="close_utc", how="left").merge(nf, on="close_utc", how="left")
        f["social_news_gap"] = f["sent_decay"] - f["news_sent_decay"]
        f["hype_no_move"] = np.where(f["ret_1"].abs() < 0.5 * f["atr_pct"], f["mention_z"], 0.0)
        # display series for the report: the bar's own sentiment, NaN when nobody posted
        f["sent_ew"] = f["sent_bar"].where(f["mentions"] > 0)
        # target: next trading bar of the same symbol
        f["next_close"] = f["c"].shift(-1)
        f["target_close_utc"] = f["close_utc"].shift(-1)
        f["y"] = np.log(f["next_close"] / f["c"])
        out.append(f)
    return pd.concat(out, ignore_index=True)
