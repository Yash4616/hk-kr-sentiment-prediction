"""Synthetic ``processed_dir`` writer used by the report tests and the demo report.

The values are random but shaped like the real pipeline output: hourly bars on
the real HKEX / KRX session grids, a 10-day social window, walk-forward
out-of-sample predictions for five models, and a metrics file computed from
those predictions so every number in the report agrees with the others.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

UTC = "UTC"

# exchange -> (name, currency, utc offset hours, bar-close times in local time)
EXCHANGES = {
    "HK": dict(
        currency="HKD",
        offset=8,
        closes=["10:30", "11:30", "12:00", "14:00", "15:00", "16:00"],
        sources=["lihkg", "telegram", "moomoo"],
        split={"lihkg": 0.4, "telegram": 0.35, "moomoo": 0.25},
    ),
    "KR": dict(
        currency="KRW",
        offset=9,
        closes=["10:00", "11:00", "12:00", "13:00", "14:00", "15:00", "15:30"],
        sources=["naver", "telegram", "daum", "blind"],
        split={"naver": 0.62, "telegram": 0.2, "daum": 0.1, "blind": 0.08},
    ),
}

# symbol, name, exchange, base price, 10-day mentions, sentiment bias, vol (per bar)
TICKERS = [
    ("0700", "Tencent Holdings", "HK", 520.0, 1480, 0.34, 0.0045),
    ("9988", "Alibaba Group", "HK", 118.4, 960, -0.18, 0.0060),
    ("3690", "Meituan", "HK", 142.6, 540, 0.05, 0.0070),
    ("1810", "Xiaomi Corp", "HK", 51.2, 735, 0.52, 0.0075),
    ("1211", "BYD Company", "HK", 342.8, 355, -0.36, 0.0065),
    ("005930", "Samsung Electronics", "KR", 71500.0, 2640, 0.21, 0.0040),
    ("000660", "SK hynix", "KR", 214000.0, 1310, 0.47, 0.0060),
    ("373220", "LG Energy Solution", "KR", 372000.0, 128, -0.08, 0.0065),
    ("005380", "Hyundai Motor", "KR", 251000.0, 505, -0.27, 0.0050),
    ("035420", "NAVER", "KR", 186000.0, 905, 0.02, 0.0055),
]

MODELS = ["random_walk", "momentum", "ridge_price", "ridge_all", "lgbm_all"]
# share of the (small) predictable component each model recovers
MODEL_SKILL = {"random_walk": 0.0, "momentum": 0.2, "ridge_price": 0.35, "ridge_all": 0.6, "lgbm_all": 0.8}

POSTS = {
    "lihkg": [
        "騰訊今日回購，支持位守住就有機會再上。",
        "成交縮左，估計要再碧下面的整數位。",
        "客觀講一句，而家估值已經唔便宜。",
        "今晚美股另一大波，明日高開機會大。",
    ],
    "telegram": [
        "Breakout above the 20-day range on rising volume, watching the retest.",
        "Southbound inflow again today, sentiment in the group is clearly positive.",
        "Earnings preview thread: consensus looks too high, trimming into strength.",
        "Short interest ticked up this week; careful with chasing here.",
    ],
    "naver": [
        "외국인 순매수 이어진다, 지지선 확인되었으니 눌림목에서 추가 매수.",
        "실적 발표 앞인데 기대가 너무 높아서 부담스럽다.",
        "거래량 실리며 저항선 돌파할 가능성 높음.",
        "기관 매도 계속된다. 단기 조정 예상.",
    ],
    "moomoo": [
        "騰訊今日回購，守住支持位，繼續持有。",
        "成交量萎縮，短線或再試低位。",
    ],
    "blind": [
        "회사 분위기 요즘 괜찮다. 내년 물량 많다고 함.",
        "성과급 줄어든다는 얘기 돌던데 주가 걱정된다.",
    ],
    "daum": [
        "반도체 업황 개선 기대감에 매수세 확대.",
        "환율 부담이 클 것 같아서 보수적으로 접근합니다.",
        "목표가 상향 리포트가 나왔지만 이미 반영된 듯.",
        "수급 주체가 바뀌고 있어서 지켜보겠습니다.",
    ],
}
HEADLINES = [
    ("{name} shares edge higher as analysts lift targets", "reuters.com", 0.45),
    ("{name} faces regulatory scrutiny over data practices", "ft.com", -0.52),
    ("{name} quarterly results land in line with expectations", "bloomberg.com", 0.05),
    ("Foreign funds rotate into {name} after a quiet week", "scmp.com", 0.31),
    ("{name} supply-chain costs weigh on near-term margins", "nikkei.com", -0.38),
]


def _local_close_grid(exchange: str, end_date: pd.Timestamp, calendar_days: int) -> pd.DatetimeIndex:
    cfg = EXCHANGES[exchange]
    days = pd.bdate_range(end=end_date, periods=int(calendar_days * 5 / 7) + 2)
    stamps = []
    for d in days:
        for hhmm in cfg["closes"]:
            local = pd.Timestamp(f"{d.date()} {hhmm}")
            stamps.append(local - pd.Timedelta(hours=cfg["offset"]))
    return pd.DatetimeIndex(stamps).tz_localize(UTC)


def _normal_two_sided_p(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2))


def _binom_p(k: int, n: int) -> float:
    try:
        from scipy.stats import binomtest

        return float(binomtest(k, n, 0.5, alternative="greater").pvalue)
    except Exception:  # pragma: no cover - scipy is a project dependency
        z = (k - 0.5 * n) / math.sqrt(0.25 * n)
        return 0.5 * _normal_two_sided_p(z)


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return float("nan")
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def make_processed(
    dir: Path,
    seed: int = 0,
    drop_source: str | None = None,
    with_live: bool = True,
    with_analysis: bool = True,
) -> Path:
    """Write a complete synthetic ``processed_dir`` and return it.

    ``drop_source`` names one social source (lihkg, telegram, naver, daum) whose
    posts are removed everywhere, as if its scraper had returned nothing.
    ``with_analysis`` also writes synthetic ``leadlag.json`` and ``events.json`` (the "Does chatter
    lead price?" tab); without them the report shows a notice instead.
    """
    dir = Path(dir)
    dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    end_date = pd.Timestamp("2026-12-02")
    as_of = pd.Timestamp("2026-12-02 09:00", tz=UTC)
    window_start = as_of - pd.Timedelta(days=10)

    bars_rows, feat_rows, snap_rows, top_items = [], [], [], {}
    oos_rows = []
    per_ticker_price = {}

    for idx, (symbol, name, ex, base, m10, bias, vol) in enumerate(TICKERS):
        cfg = EXCHANGES[ex]
        grid = _local_close_grid(ex, end_date, 60)
        n = len(grid)
        # a latent factor f[i] drives the next bar's return (about 3% of its variance), the
        # rest is noise, so no model can look much better than a random walk
        factor = rng.normal(0, 0.17 * vol, n)
        eps = rng.normal(0, 0.985 * vol, n)
        ret = np.empty(n)
        ret[0] = eps[0]
        for i in range(1, n):
            ret[i] = 0.05 * ret[i - 1] + eps[i] + factor[i - 1]
        close = base * np.exp(np.cumsum(ret) - np.cumsum(ret)[-1] + rng.normal(0, 0.01))
        close = close * (base / close[-1])  # anchor the last close to the base price
        tick = 0.05 if close[-1] < 100 and ex == "HK" else (0.2 if ex == "HK" else 100.0)
        close = np.round(close / tick) * tick
        opn = np.concatenate([[close[0]], close[:-1]]) * (1 + rng.normal(0, vol / 4, n))
        hi = np.maximum(opn, close) * (1 + np.abs(rng.normal(0, vol / 2, n)))
        lo = np.minimum(opn, close) * (1 - np.abs(rng.normal(0, vol / 2, n)))
        vlm = rng.integers(200_000, 2_000_000, n)
        bars = pd.DataFrame(
            dict(symbol=symbol, exchange=ex, close_utc=grid, o=opn, h=hi, l=lo, c=close, v=vlm)
        )
        bars_rows.append(bars)
        per_ticker_price[symbol] = bars

        # ---- bar features: mentions only inside the 10-day window -------------
        in_win = np.asarray(grid > window_start)
        n_win = int(in_win.sum())
        frac_dropped = cfg["split"].get(drop_source, 0.0) if drop_source else 0.0
        intensity = m10 / max(n_win, 1) * (1 - frac_dropped)
        mentions = np.where(in_win, rng.poisson(intensity * (0.6 + 0.8 * rng.random(n))), 0)
        sent = np.clip(bias + rng.normal(0, 0.28, n) + 0.4 * np.sin(np.arange(n) / 17.0 + idx), -1, 1)
        sent_ew = np.where(mentions > 0, sent, np.nan)
        news = np.zeros(n)
        for i in range(1, n):
            news[i] = 0.93 * news[i - 1] + rng.normal(0, 0.08) + 0.01 * np.sign(bias)
        news = np.clip(news, -0.9, 0.9)
        feat = pd.DataFrame(
            dict(
                symbol=symbol,
                exchange=ex,
                close_utc=grid,
                mentions=mentions.astype(int),
                sent_ew=sent_ew,
                news_sent_decay=news,
                has_social=(mentions > 0).astype(int),
                ret_1=np.concatenate([[0.0], np.diff(np.log(close))]),
            )
        )
        feat_rows.append(feat)

        # ---- snapshot row -----------------------------------------------------
        total = int(mentions.sum())
        m24 = int(mentions[np.asarray(grid >= grid[-1] - pd.Timedelta(hours=24))].sum())
        srcs = cfg["sources"]
        if drop_source in srcs:
            counts = {s: (0 if s == drop_source else total) for s in srcs}
        else:
            w = np.array([cfg["split"][x] for x in srcs]) * np.exp(rng.normal(0, 0.15, len(srcs)))
            parts = np.floor(total * w / w.sum()).astype(int)
            parts[0] += total - parts.sum()
            counts = dict(zip(srcs, (int(x) for x in parts)))
        social_mean = float(np.nanmean(sent_ew)) if total else float("nan")
        sent_social = round(float(np.clip(social_mean if total else 0.0, -0.95, 0.95)), 3)
        sent_news = round(float(news[-1]), 3)
        sent_score = round(float(np.clip(0.65 * sent_social + 0.35 * sent_news, -1, 1)), 3)
        direction = "Bullish" if sent_score > 0.1 else ("Bearish" if sent_score < -0.1 else "Neutral")
        price = float(close[-1])
        prev_close = float(close[-1 - len(cfg["closes"])])
        chg = (price / prev_close - 1) * 100
        pred_ret = round(float(0.10 * sent_score * 2 + rng.normal(0.0, 0.18)), 3)
        pred_price = price * (1 + pred_ret / 100)
        p_up = float(np.clip(0.5 + pred_ret * 0.35 + rng.normal(0, 0.02), 0.2, 0.8))
        coverage = "low" if total < 150 else "ok"
        if direction == "Bullish" and p_up >= 0.5:
            side = "Long"
        elif direction == "Bearish" and p_up <= 0.5:
            side = "Short"
        else:
            side = "Flat"
        atr = float(np.mean(hi[-40:] - lo[-40:]))
        if side == "Long":
            entry, stop, target = price, price - 1.6 * atr, price + 3.2 * atr
        elif side == "Short":
            entry, stop, target = price, price + 1.6 * atr, price - 3.2 * atr
        else:
            entry = stop = target = float("nan")
        rr = 2.0 if side != "Flat" else float("nan")
        size = {"Long": 4.0, "Short": 3.0, "Flat": 0.0}[side]
        if coverage == "low":
            size = min(size, 1.0)
        rationale = {
            "Long": f"{name} chatter is net positive ({sent_score:+.2f}) and the model leans up ({p_up:.0%}). "
            "Entry at the last close, stop under the nearest support, target at 2R.",
            "Short": f"{name} chatter is net negative ({sent_score:+.2f}) and the model leans down ({p_up:.0%}). "
            "Entry at the last close, stop above the nearest resistance, target at 2R.",
            "Flat": f"Signals disagree or the edge is too small ({sent_score:+.2f} sentiment, {p_up:.0%} up). No position.",
        }[side]

        def _lvl(sign: int) -> str:
            out = []
            for k in range(3):
                gap = (0.008 + 0.011 * k + rng.uniform(0, 0.004)) * sign
                lv = price * (1 + gap)
                lv = round(lv / tick) * tick
                srcs_pool = ["pivot", "swing", "volume", "round", "crowd", "atr"]
                chosen = list(rng.choice(srcs_pool, size=int(rng.integers(1, 4)), replace=False))
                out.append(dict(price=float(lv), strength=round(float(max(0.15, 0.9 - 0.25 * k + rng.normal(0, 0.06))), 2), sources=chosen))
            return json.dumps(out)

        row = dict(
            exchange=ex,
            symbol=symbol,
            name=name,
            currency=cfg["currency"],
            price=price,
            chg_1d_pct=round(chg, 2),
            mentions=total,
            mentions_24h=m24,
            mentions_lihkg=np.nan,
            mentions_telegram=np.nan,
            mentions_naver=np.nan,
            mentions_daum=np.nan,
            mentions_blind=np.nan,
            mentions_moomoo=np.nan,
            sent_social=sent_social,
            sent_news=sent_news,
            sent_score=sent_score,
            sent_delta_24h=round(float(rng.normal(0, 0.08)), 3),
            bull_ratio=round(float(np.clip(0.5 + 0.45 * sent_social, 0.05, 0.95)), 3),
            direction=direction,
            news_count=int(rng.integers(6, 26)),
            pred_price=pred_price,
            pred_ret_pct=pred_ret,
            p_up=round(p_up, 3),
            position_side=side,
            position_size_pct=size,
            entry=entry,
            stop=stop,
            target=target,
            rr=rr,
            rationale=rationale,
            supports=_lvl(-1),
            resistances=_lvl(+1),
            coverage=coverage,
        )
        for s in srcs:
            row[f"mentions_{s}"] = counts[s]
        snap_rows.append(row)

        # ---- top items ----------------------------------------------------------
        posts = []
        if not (coverage == "low" and idx % 2):  # one low-coverage ticker has no posts at all
            for k in range(8):
                s_name = srcs[k % len(srcs)]
                if s_name == drop_source or len(posts) == 3:
                    continue
                ts = as_of - pd.Timedelta(hours=float(rng.uniform(2, 200)))
                posts.append(
                    dict(
                        source=s_name,
                        ts=ts.isoformat(),
                        text=POSTS[s_name][(idx + k) % len(POSTS[s_name])],
                        likes=int(rng.integers(0, 400)),
                        views=int(rng.integers(100, 30000)) if s_name == "telegram" else None,
                        sent=round(float(np.clip(bias + rng.normal(0, 0.4), -1, 1)), 2),
                        url=f"https://example.org/{s_name}/post/{idx}{k}",
                    )
                )
        news_items = []
        for k in range(3):
            title, domain, sc = HEADLINES[(idx + k) % len(HEADLINES)]
            news_items.append(
                dict(
                    title=title.format(name=name),
                    url=f"https://example.org/news/{symbol}/{k}",
                    domain=domain,
                    ts=(as_of - pd.Timedelta(hours=float(rng.uniform(3, 120)))).isoformat(),
                    sent=round(float(np.clip(sc + rng.normal(0, 0.1), -1, 1)), 2),
                )
            )
        top_items[symbol] = dict(posts=posts, news=news_items)

        # ---- OOS predictions (walk-forward, last ~25 sessions) ---------------------
        n_oos = 25 * len(cfg["closes"])
        start = n - n_oos - 1
        last_session_start = n - len(cfg["closes"]) - 1
        for model in MODELS:
            skill = MODEL_SKILL[model]
            for i in range(start, n - 1):
                actual = close[i + 1]
                predicted_ret = skill * factor[i] + (rng.normal(0, 0.08 * vol) if skill else 0.0)
                oos_rows.append(
                    dict(
                        exchange=ex,
                        symbol=symbol,
                        close_utc=grid[i],
                        target_close_utc=grid[i + 1],
                        actual_price=float(actual),
                        pred_price=float(close[i] * np.exp(predicted_ret)),
                        model=model,
                        is_holdout=bool(i >= last_session_start),
                    )
                )

    snap = pd.DataFrame(snap_rows)
    bars = pd.concat(bars_rows, ignore_index=True)
    feats = pd.concat(feat_rows, ignore_index=True)
    oos = pd.DataFrame(oos_rows)

    snap.to_parquet(dir / "snapshot.parquet", index=False)
    bars.to_parquet(dir / "bars_60m.parquet", index=False)
    feats.to_parquet(dir / "bar_features.parquet", index=False)
    oos.to_parquet(dir / "oos_predictions.parquet", index=False)
    (dir / "top_items.json").write_text(json.dumps(top_items, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- metrics (computed from the synthetic OOS so the report is self-consistent) --------
    close_at = bars.set_index(["symbol", "close_utc"])["c"]
    oos = oos.join(close_at.rename("last_close"), on=["symbol", "close_utc"])
    metrics: dict = {"as_of": as_of.isoformat(), "synthetic": True}
    cov = {}
    for ex, cfg in EXCHANGES.items():
        sub = snap[snap.exchange == ex]
        cov[ex] = {s: int(sub[f"mentions_{s}"].fillna(0).sum()) for s in cfg["sources"]}
        cov[ex]["news"] = int(sub["news_count"].sum())
    metrics["coverage"] = cov
    metrics["sentiment_check"] = {
        "HK": dict(n=120, acc_model=0.68, acc_lexicon=0.59, acc_ensemble=0.72),
        "KR": dict(n=120, acc_model=0.64, acc_lexicon=0.57, acc_ensemble=0.69),
    }

    def model_stats(df: pd.DataFrame) -> dict:
        err = df.pred_price - df.actual_price
        pr = np.sign(df.pred_price - df.last_close)
        ar = np.sign(df.actual_price - df.last_close)
        hit = int((pr == ar).sum())
        n_ = int(len(df))
        no_call = bool((pr == 0).all())  # a random walk never calls a direction
        return dict(
            mae=float(err.abs().mean()),
            rmse=float(np.sqrt((err**2).mean())),
            mape=float((err.abs() / df.actual_price).mean() * 100),
            hit_rate=float("nan") if no_call else hit / n_,
            hit_p=float("nan") if no_call else _binom_p(hit, n_),
            ic=float("nan") if no_call else _spearman((df.pred_price / df.last_close - 1).to_numpy(), (df.actual_price / df.last_close - 1).to_numpy()),
            n=n_,
        )

    rng2 = np.random.default_rng(seed + 1)
    for ex in EXCHANGES:
        d = oos[oos.exchange == ex]
        models = {m: model_stats(d[d.model == m]) for m in MODELS}
        # error is in price units across tickers of different scale, so rank on MAPE
        best = min(models, key=lambda m: models[m]["mape"])
        b = d[d.model == best]
        rw = d[d.model == "random_walk"]
        e_rw = ((rw.pred_price - rw.actual_price) / rw.actual_price).to_numpy() ** 2
        e_b = ((b.pred_price - b.actual_price) / b.actual_price).to_numpy() ** 2
        diff = e_rw - e_b
        stat = float(diff.mean() / (diff.std(ddof=1) / math.sqrt(len(diff))))
        base = models[best]
        ablation = [
            dict(features="Price only", mae=base["mae"] * 1.012, rmse=base["rmse"] * 1.010, hit_rate=max(0.45, base["hit_rate"] - 0.025)),
            dict(features="Price + news", mae=base["mae"] * 1.006, rmse=base["rmse"] * 1.005, hit_rate=max(0.45, base["hit_rate"] - 0.014)),
            dict(features="Price + social", mae=base["mae"] * 1.003, rmse=base["rmse"] * 1.002, hit_rate=max(0.45, base["hit_rate"] - 0.008)),
            dict(features="Price + social + news", mae=base["mae"], rmse=base["rmse"], hit_rate=base["hit_rate"]),
        ]
        null = np.clip(rng2.normal(0.5, 0.022, 200), 0.4, 0.62)
        real = base["hit_rate"]
        hold = b[b.is_holdout]
        hs = model_stats(hold) if len(hold) else None
        metrics[ex] = dict(
            n_obs=int(len(b)),
            best_model=best,
            models=models,
            ablation=ablation,
            dm_test=dict(model=best, vs="random_walk", stat=stat, p=_normal_two_sided_p(stat)),
            permutation=dict(
                metric="hit_rate",
                real=float(real),
                null=[float(x) for x in null],
                p=float((1 + (null >= real).sum()) / (len(null) + 1)),
            ),
            holdout=dict(model=best, mae=hs["mae"], rmse=hs["rmse"], hit_rate=hs["hit_rate"], n=hs["n"]) if hs else None,
            daily=(
                dict(mae=base["mae"] * 3.1, rmse=base["rmse"] * 3.2, hit_rate=0.55, n=24) if ex == "HK" else None
            ),
        )
    (dir / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")

    # ---- live predictions -------------------------------------------------------------------
    live_path = dir / "live_predictions.csv"
    if live_path.exists():
        live_path.unlink()
    if with_live:
        rows = []
        for day_back in (3, 2, 1, 0):
            for sym, name, ex, base, *_ in TICKERS:
                bsub = per_ticker_price[sym]
                cfg = EXCHANGES[ex]
                k = len(cfg["closes"])
                i = len(bsub) - 1 - day_back * k
                last = float(bsub.c.iloc[i - 1])
                nxt = float(bsub.c.iloc[i]) if day_back > 0 else float("nan")
                r = float(rng.normal(0.0, 0.2))
                pred = last * (1 + r / 100)
                rows.append(
                    dict(
                        made_at_utc=(bsub.close_utc.iloc[i - 1] + pd.Timedelta(minutes=4)).isoformat(),
                        exchange=ex,
                        symbol=sym,
                        as_of_close_utc=bsub.close_utc.iloc[i - 1].isoformat(),
                        target_close_utc=bsub.close_utc.iloc[i].isoformat(),
                        last_price=last,
                        pred_price=pred,
                        pred_ret_pct=r,
                        p_up=float(np.clip(0.5 + r * 0.3, 0.2, 0.8)),
                        actual_price=nxt,
                        abs_err=abs(pred - nxt) if day_back > 0 else float("nan"),
                        dir_hit=(1 if (pred - last) * (nxt - last) > 0 else 0) if day_back > 0 else float("nan"),
                    )
                )
        pd.DataFrame(rows).to_csv(live_path, index=False)
    for name in ("leadlag.json", "events.json"):
        if (dir / name).exists():
            (dir / name).unlink()
    if with_analysis:
        write_analysis(dir, seed)
    return dir


def write_analysis(dir: Path, seed: int = 0) -> None:
    """Synthetic ``leadlag.json`` and ``events.json`` shaped like the output of ``senti analysis``.

    Uses its own random stream, so adding it does not change any other synthetic number."""
    from senti.features import leadlag as ll

    rng = np.random.default_rng(seed + 2)
    lags = list(ll.LAGS)

    def curve(peak_lag: int, height: float) -> list[float]:
        return [float(height * math.exp(-0.8 * abs(k - peak_lag)) + rng.normal(0, 0.03)) for k in lags]

    leadlag, events = {}, {}
    for ex, cfg in EXCHANGES.items():
        s1, s2 = cfg["sources"][:2]
        series = {"social": curve(-1, 0.42), s1: curve(-1, 0.46), s2: curve(0, 0.14), "news": curve(2, 0.07)}
        n_times = 47
        band = 1.96 / math.sqrt(n_times)
        boot = 0.14
        leadlag[ex] = {
            "lags": lags, "series": series, "band": band, "bootstrap95": boot, "n_times": n_times,
            "bootstrap95_by_series": {"social": boot, s1: 0.15, s2: 0.17, "news": 0.13},
            "verdict": ll.lead_lag_verdict(lags, series["social"], max(band, boot)),
        }
        h = list(ll.HORIZONS)
        base = [0.0002 * k for k in h]
        bull = [0.0006 * k + float(rng.normal(0, 0.0004)) for k in h]
        bear = [-0.0005 * k + float(rng.normal(0, 0.0004)) for k in h]
        spread = [0.0025 * math.sqrt(k) for k in h]
        side_bull = {"mean": bull, "lo": [m - w for m, w in zip(bull, spread)], "hi": [m + w for m, w in zip(bull, spread)], "n": 9}
        side_bear = {"mean": bear, "lo": [m - w for m, w in zip(bear, spread)], "hi": [m + w for m, w in zip(bear, spread)], "n": 6}
        tickers = [t for t in TICKERS if t[2] == ex]
        examples = [
            {"symbol": t[0], "time_local": f"Mon 30 Nov {10 + i}:30", "mentions": 14 - 2 * i, "sent": 0.45 - 0.2 * i,
             "ret_6h_pct": float(rng.normal(0, 0.6)), "mention_z": 3.4 - 0.3 * i}
            for i, t in enumerate(tickers)
        ]
        events[ex] = {
            "h": h, "bull": side_bull, "bear": side_bear, "baseline": base, "n_events": 15, "n_open_bar": 8,
            "verdict": ll.event_verdict(side_bull, side_bear, base, n_open=8), "examples": examples,
        }
    for name, payload in (("leadlag.json", leadlag), ("events.json", events)):
        (Path(dir) / name).write_text(json.dumps(ll.jsonable(payload), indent=1), encoding="utf-8")


if __name__ == "__main__":  # pragma: no cover
    import sys

    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/demo_processed")
    print(make_processed(target))
