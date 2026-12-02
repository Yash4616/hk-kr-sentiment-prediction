"""Pipeline stages. Each stage reads/writes files under data/ so it can be re-run on its own."""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from senti.config import INTERIM, PROCESSED, REPORTS, Settings
from senti.features.aggregate import build_bar_features, engagement_weight
from senti.features.levels import compute_levels
from senti.features.technical import add_technicals, daily_atr
from senti.ingest import apify_runner, normalize
from senti.ingest.news_exa import fetch_all_news
from senti.ingest.prices import fetch_bars
from senti.model import train as tr
from senti.model.daily import build_daily_frame, evaluate_daily, predict_next_day
from senti.nlp.lang import detect_lang
from senti.nlp.prepare import prepare_posts
from senti.nlp.calibrate import GOLD
from senti.nlp.ensemble import score_social
from senti.nlp.sentiment import cache_from, score_news
from senti.nlp.textprices import extract_price_mentions
from senti.nlp.positioning import crowd_positioning
from senti.signals.dossier import add_touch_probabilities, backtest_vote, daily_sigma, direction_vote
from senti.signals.narrative import narrative_items
from senti.signals.position import Position, suggest_position

log = logging.getLogger(__name__)
for d in (INTERIM, PROCESSED, REPORTS):
    d.mkdir(parents=True, exist_ok=True)

LIVE_FILE = PROCESSED / "live_predictions.csv"
LIVE_DTYPES = {"symbol": str, "exchange": str, "made_at_utc": str, "as_of_close_utc": str, "target_close_utc": str}


def _as_of_path() -> pd.Timestamp:
    p = INTERIM / "as_of.txt"
    return pd.Timestamp(p.read_text().strip()) if p.exists() else pd.Timestamp.now(tz="UTC")


# ---------------------------------------------------------------- ingest
def scrape(settings: Settings, as_of: pd.Timestamp, sources: list[str] | None = None) -> str:
    run_id = as_of.strftime("%Y%m%dT%H%MZ")
    apify_runner.run_jobs(settings, apify_runner.build_jobs(settings, as_of, sources), run_id)
    (INTERIM / "as_of.txt").write_text(as_of.isoformat())
    return run_id


def backfill(settings: Settings) -> dict:
    """Scrape the missing span of any series that stopped at its page cap; archived as <run_id>_backfill."""
    as_of = _as_of_path()
    posts = pd.read_parquet(INTERIM / "posts.parquet")
    jobs = apify_runner.backfill_jobs(settings, as_of, posts)
    if not jobs:
        return {}
    res = apify_runner.run_jobs(settings, jobs, as_of.strftime("%Y%m%dT%H%MZ") + "_backfill")
    return {k: len(v) for k, v in res.items()}


def ingest(settings: Settings, as_of: pd.Timestamp | None = None, fetch_news: bool = True) -> None:
    as_of = as_of or _as_of_path()
    (INTERIM / "as_of.txt").write_text(as_of.isoformat())
    start, end = apify_runner.window(settings, as_of)
    srcs = [s for ex in settings.exchanges.values() for s in ex.sources]
    raw = {s: apify_runner.load_raw(s) for s in srcs}
    posts = normalize.normalize_all(raw)
    posts = posts[(posts["ts_utc"] >= start) & (posts["ts_utc"] <= end)]
    posts.to_parquet(INTERIM / "posts.parquet")
    log.info("posts: %s", posts.groupby("source").size().to_dict())
    if fetch_news or not (INTERIM / "news.parquet").exists():
        news = fetch_all_news(settings, start, end, n=int(settings.raw["news"]["results_per_query"]))
        news.to_parquet(INTERIM / "news.parquet")
        log.info("news: %d items", len(news))
    for interval in ("60m", "1d"):
        bars = fetch_bars(settings, interval, settings.price_lookback_days, now_utc=as_of)
        bars.to_parquet(INTERIM / f"bars_{interval}.parquet")
        log.info("bars %s: %d rows", interval, len(bars))


# ---------------------------------------------------------------- score
def score(settings: Settings, use_model: bool = True) -> None:
    posts = pd.read_parquet(INTERIM / "posts.parquet")
    prepared = prepare_posts(posts, settings)
    old = INTERIM / "scored_posts.parquet"
    cfg = settings.raw["sentiment"]
    cache = None
    if use_model and old.exists():
        prev = pd.read_parquet(old)
        if "m_social" in prev:
            prev = prev.assign(sent_model=prev["m_social"])
        cache = cache_from(prev, int(cfg.get("max_chars", 240)))
    gold = pd.read_csv(GOLD, dtype={"ticker": str, "post_id": str}) if GOLD.exists() else None
    scored, check_ = score_social(prepared, posts, gold, cfg, use_model, cache)
    log.info("sentiment check (cross-validated): %s", {k: round(v.get("acc_combiner_cv", float("nan")), 3) for k, v in check_.items()})
    scored.to_parquet(INTERIM / "scored_posts.parquet")
    news_p = INTERIM / "news.parquet"
    news = pd.read_parquet(news_p) if news_p.exists() else pd.DataFrame()
    if not news.empty:
        news = _fix_news(news)
    score_news(news, settings.raw["sentiment"], use_model).to_parquet(INTERIM / "news_scored.parquet")
    log.info("scored %d post-ticker rows, %d news", len(scored), len(news))


def _fix_news(news: pd.DataFrame) -> pd.DataFrame:
    """Exa returns some items with a date but no time (00:00:00Z). Those are moved to the end of that
    UTC day so they cannot be seen by bars of the same day (no look-ahead). The language is taken
    from the article itself, not from the query that found it."""
    news = news.copy()
    ts = pd.to_datetime(news["ts_utc"], utc=True)
    news["date_only"] = ts == ts.dt.normalize()
    news["ts_utc"] = ts.where(~news["date_only"], ts + pd.Timedelta(hours=23, minutes=59, seconds=59))
    news["lang"] = (news["title"].fillna("") + " " + news["text"].fillna("").str[:300]).map(detect_lang)
    return news


# ---------------------------------------------------------------- features
def features(settings: Settings) -> pd.DataFrame:
    bars = add_technicals(pd.read_parquet(INTERIM / "bars_60m.parquet"))
    posts = pd.read_parquet(INTERIM / "scored_posts.parquet")
    news = pd.read_parquet(INTERIM / "news_scored.parquet")
    start, _ = apify_runner.window(settings, _as_of_path())
    feat = build_bar_features(bars, posts, news, settings.exchanges, window_start=start)
    feat.to_parquet(PROCESSED / "bar_features.parquet")
    bars[["symbol", "exchange", "open_utc", "close_utc", "o", "h", "l", "c", "v"]].to_parquet(PROCESSED / "bars_60m.parquet")
    return feat


# ---------------------------------------------------------------- model
def _model_frame(feat: pd.DataFrame, settings: Settings, ex: str, as_of: pd.Timestamp) -> pd.DataFrame:
    start, _ = apify_runner.window(settings, as_of)
    # one day of warm-up so decayed sentiment is not starting from zero
    d = feat[(feat["exchange"] == ex) & (feat["close_utc"] >= start + pd.Timedelta(days=1))]
    return d.sort_values(["close_utc", "symbol"]).reset_index(drop=True)


def model(settings: Settings, n_perm: int = 100) -> dict:
    as_of = _as_of_path()
    feat = pd.read_parquet(PROCESSED / "bar_features.parquet")
    mcfg = settings.raw["model"]
    results, oos_all, latest = {}, [], []
    for ex_code, ex in settings.exchanges.items():
        d_all = _model_frame(feat, settings, ex_code, as_of)
        d = d_all.dropna(subset=["y"])
        if len(d) < 50:
            log.warning("%s: only %d rows with a realised target, skipping the model", ex_code, len(d))
            continue
        res, oos = tr.evaluate_exchange(d, ex.tz, int(mcfg["min_train_bars"]), int(mcfg["embargo_bars"]), n_perm)
        res["daily"] = None          # res["validated_edge"]: see train.edge_gate
        results[ex_code] = res
        best = res["best_learned_model"]
        oos_all.append(oos.assign(model=best, pred_price=oos["c"] * np.exp(oos[best]), actual_price=oos["next_close"]))
        reg, feats, clf = tr.fit_final(d, best)
        last = d_all.sort_values("close_utc").groupby("symbol").tail(1)
        X = last[feats].astype(float).fillna(0).to_numpy()
        Xa = last[tr.FEATURE_SETS["all"]].astype(float).fillna(0).to_numpy()
        latest.append(last[["exchange", "symbol", "close_utc", "c"]].assign(
            pred_ret=reg.predict(X), p_up=clf.predict_proba(Xa)[:, 1], model=best, validated_edge=res["validated_edge"]))
        log.info("%s: best=%s rmse=%.1f rw=%.1f", ex_code, best, res["models"][best]["rmse"], res["models"]["random_walk"]["rmse"])
    # secondary horizon: next trading-day close, same walk-forward rules
    start, _ = apify_runner.window(settings, as_of)
    daily_frame = build_daily_frame(pd.read_parquet(INTERIM / "bars_1d.parquet"), pd.read_parquet(INTERIM / "scored_posts.parquet"),
                                    pd.read_parquet(INTERIM / "news_scored.parquet"), settings.exchanges, start)
    day_preds = []
    for ex_code, ex in settings.exchanges.items():
        f = daily_frame[daily_frame["exchange"] == ex_code]
        if ex_code in results and len(f):
            dres, _ = evaluate_daily(f, ex.tz, n_perm=n_perm)
            results[ex_code]["daily"] = dres
            pick = dres.get("model") if dres.get("model") in ("ridge_price", "ridge_all") else "ridge_all"
            day_preds.append(predict_next_day(f, pick).assign(model=pick, validated_edge=bool(dres.get("validated_edge"))))
            results[ex_code]["vote_backtest"] = backtest_vote(f, pd.read_parquet(INTERIM / "bars_1d.parquet"))
    if day_preds:
        pd.concat(day_preds, ignore_index=True).to_parquet(INTERIM / "latest_day_predictions.parquet")
    if not oos_all:
        log.warning("no exchange had enough rows to model; nothing written")
        (INTERIM / "model_results.json").write_text(json.dumps(results, default=float, indent=1))
        return results
    oos_df = pd.concat(oos_all, ignore_index=True)
    oos_df[["exchange", "symbol", "close_utc", "target_close_utc", "actual_price", "pred_price", "model", "is_holdout",
            "y", "random_walk", "momentum", "ridge_price", "ridge_social", "ridge_news", "ridge_all", "lgbm_all", "p_up"]
           ].to_parquet(PROCESSED / "oos_predictions.parquet")
    pd.concat(latest, ignore_index=True).to_parquet(INTERIM / "latest_predictions.parquet")
    (INTERIM / "model_results.json").write_text(json.dumps(results, default=float, indent=1))
    return results


# ---------------------------------------------------------------- snapshot
def _direction(x: float) -> str:
    return "Bullish" if x > 0.05 else "Bearish" if x < -0.05 else "Neutral"


def _decayed_mean(ts: pd.Series, val: pd.Series, w: pd.Series, as_of: pd.Timestamp, halflife_h: float = 48) -> float:
    if len(val) == 0:
        return float("nan")
    # items stamped after as_of (date-only news moved to 23:59) count as fresh, never as more than fresh
    age = ((as_of - ts).dt.total_seconds() / 3600).clip(lower=0)
    ww = w * np.exp(-np.log(2) * age / halflife_h)
    return float((ww * val).sum() / ww.sum()) if ww.sum() > 0 else float("nan")


def snapshot(settings: Settings) -> pd.DataFrame:
    as_of = _as_of_path()
    posts = pd.read_parquet(INTERIM / "scored_posts.parquet")
    posts = posts[~posts["is_spam"] & ~posts["is_dup"]].copy()
    posts["w"] = engagement_weight(posts)
    news = pd.read_parquet(INTERIM / "news_scored.parquet")
    b60 = pd.read_parquet(INTERIM / "bars_60m.parquet")
    b1d = pd.read_parquet(INTERIM / "bars_1d.parquet")
    latest = pd.read_parquet(INTERIM / "latest_predictions.parquet").set_index("symbol")
    day_p = INTERIM / "latest_day_predictions.parquet"
    latest_day = pd.read_parquet(day_p).set_index("symbol") if day_p.exists() else pd.DataFrame()
    cost = float(settings.raw["model"]["cost_bps"])
    rows, top = [], {}
    for ex_code, ex in settings.exchanges.items():
        for t in ex.tickers:
            p = posts[posts["ticker"] == t.symbol]
            n = news[news["symbol"] == t.symbol] if not news.empty else news
            d1 = b1d[b1d["symbol"] == t.symbol].sort_values("close_utc")
            h1 = b60[b60["symbol"] == t.symbol].sort_values("close_utc")
            if d1.empty and h1.empty:
                log.warning("%s: no price bars, skipped in the snapshot", t.symbol)
                continue
            price, price_ts, prev = _current_price(d1, h1)
            s_soc = _decayed_mean(p["ts_utc"], p["sent"], p["w"], as_of)
            s_news = _decayed_mean(n["ts_utc"], n["sent"], pd.Series(1.0, index=n.index), as_of, 72) if len(n) else np.nan
            score = np.nansum([0.7 * s_soc if s_soc == s_soc else 0, 0.3 * s_news if s_news == s_news else 0]) / \
                (0.7 * (s_soc == s_soc) + 0.3 * (s_news == s_news) or 1)
            last24 = p[p["ts_utc"] > as_of - pd.Timedelta(hours=24)]
            prior = p[p["ts_utc"] <= as_of - pd.Timedelta(hours=24)]
            pos, neg = (p["sent"] > 0.1).sum(), (p["sent"] < -0.1).sum()
            crowd = []
            for txt, lang, w in zip(p["text_clean"], p["lang"], p["w"]):
                crowd += [(v, float(w)) for v in extract_price_mentions(txt, lang)]
            atr = daily_atr(d1) if len(d1) else np.nan
            lv = compute_levels(d1, h1, price, crowd, n_each=2).to_dict()
            sigma = daily_sigma(d1) if len(d1) else np.nan
            lv = {k: add_touch_probabilities(v, price, sigma) for k, v in lv.items()}
            crowd_pos = crowd_positioning(p[["text_clean", "lang", "w"]], price)
            hold = p[p["holder_verified"].fillna(False).astype(bool)] if "holder_verified" in p else p.iloc[:0]
            s_hold = _decayed_mean(hold["ts_utc"], hold["sent"], hold["w"], as_of) if len(hold) >= 10 else np.nan
            ins = p[(p["source"] == "blind") & (p["context"] == "insider")]
            s_ins = float((ins["sent"] * ins["w"]).sum() / ins["w"].sum()) if len(ins) >= 3 else np.nan
            pr = latest.loc[t.symbol] if t.symbol in latest.index else None
            pred_ret = float(pr["pred_ret"]) if pr is not None else 0.0
            # the forecast is a return from the bar the model last saw (for KR the 15:00 hourly bar,
            # not the 15:30 closing auction), so the predicted price is built on that bar's close
            base_c = float(pr["c"]) if pr is not None else price
            base_ts = pd.Timestamp(pr["close_utc"]) if pr is not None else price_ts
            p_up = float(pr["p_up"]) if pr is not None else 0.5
            validated = bool(pr["validated_edge"]) if pr is not None and "validated_edge" in pr else False
            if validated:
                pos_ = suggest_position(price, pred_ret, p_up, float(np.nan_to_num(score)), lv["supports"], lv["resistances"], atr, cost)
            else:
                pos_ = Position("Flat", 0.0, np.nan, np.nan, np.nan, np.nan,
                                f"No model beat the random walk out of sample on {ex_code}, so no position is taken. "
                                f"The forecast ({pred_ret * 100:+.2f}%, P(up) {p_up:.0%}) is logged for the live check only.")
            src_counts = {src: int((p["source"] == src).sum()) for src in ex.sources}
            thin = [f"{src} {n_}" for src, n_ in src_counts.items() if n_ < 5]
            row = {
                "exchange": ex_code, "symbol": t.symbol, "name": t.name, "currency": ex.currency,
                "price": price, "chg_1d_pct": (price / prev - 1) * 100 if prev == prev else np.nan,
                "mentions": int(len(p)), "mentions_24h": int(len(last24)),
                "sent_social": s_soc, "sent_news": s_news, "sent_score": float(score),
                "sent_delta_24h": (last24["sent"].mean() - prior["sent"].mean()) if len(last24) and len(prior) else np.nan,
                "bull_ratio": pos / (pos + neg) if pos + neg else np.nan, "direction": _direction(float(score)),
                "news_count": int(len(n)),
                "price_time_utc": price_ts.isoformat(),
                "pred_price": base_c * np.exp(pred_ret), "pred_ret_pct": pred_ret * 100, "p_up": p_up,
                "pred_base_price": base_c, "pred_base_time_utc": base_ts.isoformat(),
                "pred_model": pr["model"] if pr is not None else None, "validated_edge": validated,
                "position_side": pos_.side, "position_size_pct": pos_.size_pct, "entry": pos_.entry, "stop": pos_.stop,
                "target": pos_.target, "rr": pos_.rr, "rationale": pos_.rationale,
                "supports": json.dumps(lv["supports"]), "resistances": json.dumps(lv["resistances"]),
                "coverage": "ok" if len(p) >= 20 else "low",
                "coverage_note": ("few posts from: " + ", ".join(thin)) if thin else "",
            }
            for src in dict.fromkeys(s_ for e in settings.exchanges.values() for s_ in e.sources):
                row[f"mentions_{src}"] = int((p["source"] == src).sum()) if src in ex.sources else np.nan
            nd = latest_day.loc[t.symbol] if t.symbol in latest_day.index else None
            row["pred_day_price"] = float(nd["c"]) * np.exp(float(nd["pred_ret"])) if nd is not None else np.nan
            row["pred_day_ret_pct"] = float(nd["pred_ret"]) * 100 if nd is not None else np.nan
            c5 = d1["c"].to_numpy(dtype=float)
            ret5 = float(np.log(price / c5[-6])) if len(c5) >= 6 else np.nan
            excluded = {}
            if not validated:
                excluded["Next-hour model"] = "no validated edge"
            if nd is None or not bool(nd.get("validated_edge", False)):
                excluded["Next-session model"] = "no validated edge"
            label, votes, detail = direction_vote({
                "Social mood": s_soc, "Mood trend, 24h": row["sent_delta_24h"], "News tone": s_news,
                "Crowd buy/sell intent": crowd_pos["net_intent"], "Next-hour model": pred_ret,
                "Next-session model": float(nd["pred_ret"]) if nd is not None else np.nan, "Price trend, 5 sessions": ret5,
            }, excluded)
            row.update({
                "sentiment_label": row["direction"], "direction": label, "direction_detail": detail,
                "direction_votes": json.dumps(votes), "daily_sigma_pct": sigma * 100,
                **{f"crowd_{k}": v for k, v in crowd_pos.items()},
                "holder_posts": int(len(hold)), "sent_holders": s_hold,
                "insider_posts": int(len(ins)), "sent_insiders": s_ins,
            })
            items = narrative_items(row, lv["supports"], lv["resistances"], settings.window_days)
            row["narrative"] = " ".join(t for _, t in items)
            row["narrative_items"] = json.dumps(items, ensure_ascii=False)
            rows.append(row)
            tp = p.assign(score_=p["w"] * (0.5 + p["sent"].abs())).nlargest(3, "score_")
            top[t.symbol] = {
                "posts": [{"source": r.source, "ts": r.ts_utc.isoformat(), "text": r.text_clean[:280], "likes": float(np.nan_to_num(r.likes)),
                           "views": float(np.nan_to_num(r.views)), "sent": float(r.sent), "url": r.url} for r in tp.itertuples()],
                "news": [{"title": r.title, "url": r.url, "domain": r.domain, "ts": r.ts_utc.isoformat(), "sent": float(r.sent)}
                         for r in n.sort_values("ts_utc", ascending=False).head(3).itertuples()] if len(n) else [],
            }
    snap = pd.DataFrame(rows)
    snap.to_parquet(PROCESSED / "snapshot.parquet")
    snap.drop(columns=["supports", "resistances"]).assign(
        S1=[json.loads(s)[0]["price"] if json.loads(s) else np.nan for s in snap["supports"]],
        S2=[json.loads(s)[1]["price"] if len(json.loads(s)) > 1 else np.nan for s in snap["supports"]],
        R1=[json.loads(s)[0]["price"] if json.loads(s) else np.nan for s in snap["resistances"]],
        R2=[json.loads(s)[1]["price"] if len(json.loads(s)) > 1 else np.nan for s in snap["resistances"]],
    ).to_csv(PROCESSED / f"snapshot_{as_of.strftime('%Y%m%d')}.csv", index=False, encoding="utf-8-sig")
    (PROCESSED / "top_items.json").write_text(json.dumps(top, ensure_ascii=False, indent=1), encoding="utf-8")
    _log_live(snap, latest, as_of)
    _write_metrics(settings, as_of, posts, news)
    return snap


def _current_price(d1: pd.DataFrame, h1: pd.DataFrame) -> tuple[float, pd.Timestamp, float]:
    """Latest known close (daily or hourly, whichever closed last), its time, and the previous daily close."""
    cands = [(b["close_utc"].iloc[-1], float(b["c"].iloc[-1])) for b in (d1, h1) if len(b)]
    ts, price = max(cands, key=lambda x: x[0])
    before = d1[d1["close_utc"] < ts - pd.Timedelta(hours=1)]
    prev = float(before["c"].iloc[-1]) if len(before) else np.nan
    return price, ts, prev


def _log_live(snap: pd.DataFrame, latest: pd.DataFrame, as_of: pd.Timestamp) -> None:
    """Append this run's n+1 forecasts to the live log. The base is the bar the model forecast from
    (its close and time); the target is the next 60m bar that closes after it. A re-run on the same
    base bar replaces the earlier entry, so the log always holds the forecast the report shows."""
    rows = []
    for r in snap.itertuples():
        if r.symbol not in latest.index:
            continue
        rows.append({
            "made_at_utc": pd.Timestamp.now(tz="UTC").isoformat(), "exchange": r.exchange, "symbol": r.symbol,
            "as_of_close_utc": pd.Timestamp(r.pred_base_time_utc).isoformat(), "target_close_utc": "",
            "last_price": float(r.pred_base_price), "pred_price": float(r.pred_price), "pred_ret_pct": float(r.pred_ret_pct),
            "p_up": float(r.p_up), "actual_price": np.nan, "abs_err": np.nan, "dir_hit": np.nan,
        })
    new = pd.DataFrame(rows)
    if LIVE_FILE.exists():
        old = pd.read_csv(LIVE_FILE, dtype=LIVE_DTYPES)
        scored = old[old["actual_price"].notna() & (old["actual_price"].astype(str) != "")]
        open_old = old.drop(scored.index)
        merged = pd.concat([open_old, new]).drop_duplicates(["symbol", "as_of_close_utc"], keep="last")
        new = pd.concat([scored, merged])
    new.to_csv(LIVE_FILE, index=False)


def _write_metrics(settings: Settings, as_of: pd.Timestamp, posts: pd.DataFrame, news: pd.DataFrame) -> None:
    res = json.loads((INTERIM / "model_results.json").read_text())
    cov = {}
    for ex_code, ex in settings.exchanges.items():
        p = posts[posts["exchange"] == ex_code]
        cov[ex_code] = {s: int((p["source"] == s).sum()) for s in ex.sources}
        cov[ex_code]["news"] = int((news["exchange"] == ex_code).sum()) if not news.empty else 0
    gold = PROCESSED / "sentiment_check.json"
    out = {"as_of": as_of.isoformat(), "coverage": cov,
           "sentiment_check": json.loads(gold.read_text()) if gold.exists() else {}, **res}
    (PROCESSED / "metrics.json").write_text(json.dumps(out, default=float, indent=1))


# ---------------------------------------------------------------- live check
def check(settings: Settings) -> pd.DataFrame:
    """Score logged forecasts whose next 60m bar has now closed."""
    if not LIVE_FILE.exists():
        return pd.DataFrame()
    live = pd.read_csv(LIVE_FILE, dtype=LIVE_DTYPES, keep_default_na=False, na_values={"actual_price": [""], "abs_err": [""], "dir_hit": [""]})
    for c in ("actual_price", "abs_err", "dir_hit"):
        live[c] = pd.to_numeric(live[c], errors="coerce")
    open_ = live[live["actual_price"].isna()]
    if open_.empty:
        return live
    oldest = pd.to_datetime(open_["as_of_close_utc"], utc=True).min()
    days = int(max(7, (pd.Timestamp.now(tz="UTC") - oldest).days + 3))
    bars = fetch_bars(settings, "60m", min(days, 59))
    for i, r in live[live["actual_price"].isna()].iterrows():
        b = bars[(bars["symbol"] == r["symbol"]) & (bars["close_utc"] > pd.Timestamp(r["as_of_close_utc"]))].sort_values("close_utc")
        if b.empty:
            continue
        nxt = b.iloc[0]
        live.loc[i, "target_close_utc"] = nxt["close_utc"].isoformat()
        live.loc[i, "actual_price"] = float(nxt["c"])
        live.loc[i, "abs_err"] = abs(float(nxt["c"]) - r["pred_price"])
        move, called = float(nxt["c"]) - r["last_price"], r["pred_price"] - r["last_price"]
        # as in the backtest metrics, a zero move (or a zero forecast) is neither a hit nor a miss
        live.loc[i, "dir_hit"] = float(np.sign(move) == np.sign(called)) if move != 0 and called != 0 else np.nan
    live.to_csv(LIVE_FILE, index=False)
    return live


# ---------------------------------------------------------------- analysis
def analysis(settings: Settings) -> dict:
    """Does chatter lead price? Lead/lag cross-correlations and a buzz-spike event study per exchange.

    Reads bar_features.parquet; writes leadlag.json and events.json next to it. Only bars that
    carry social data (window start + 1 day on) are used."""
    from senti.features import leadlag as ll

    as_of = _as_of_path()
    feat = pd.read_parquet(PROCESSED / "bar_features.parquet")
    start, _ = apify_runner.window(settings, as_of)
    cutoff = start + pd.Timedelta(days=1)
    lead, events = {}, {}
    for ex_code, ex in settings.exchanges.items():
        lead[ex_code] = ll.lead_lag(feat, ex_code, ex.sources, cutoff)
        events[ex_code] = ll.event_study(feat, ex_code, cutoff, ex.tz)
        log.info("%s lead/lag: %s", ex_code, lead[ex_code]["verdict"])
        log.info("%s events (%d): %s", ex_code, events[ex_code]["n_events"], events[ex_code]["verdict"])
    for name, payload in (("leadlag.json", lead), ("events.json", events)):
        (PROCESSED / name).write_text(json.dumps(ll.jsonable(payload), ensure_ascii=False, allow_nan=False, indent=1), encoding="utf-8")
    return {"leadlag": lead, "events": events}


def report(settings: Settings):
    from senti.report.build import build_report

    as_of = _as_of_path()
    return build_report(PROCESSED, REPORTS / f"report_{as_of.strftime('%Y%m%d')}.html")
