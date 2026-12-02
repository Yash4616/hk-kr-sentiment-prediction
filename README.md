# HK & KR Retail Sentiment → n+1 Price Prediction

A Python pipeline that scrapes retail investor chatter about **5 Hang Seng (HKEX)** and **5 KOSPI (KRX)** stocks with **Apify**, adds recent news from **Exa**, scores sentiment with a model plus a Cantonese and Korean retail-slang lexicon, aligns everything to **UTC hourly price bars**, and predicts the **next bar's price (n+1)**. Predictions are scored with walk-forward out-of-sample validation and a live forward check. The output is a self-contained visual report per exchange.

## Results (10-day window ending 2 Dec 2026 09:05 UTC)

| | Hong Kong | Korea |
|---|---|---|
| Social posts matched to the 5 stocks | 137 (Telegram 113, LIHKG 24) | 99,633 (Naver 99,433, Daum 200) |
| Exa news items | 144 | 139 |
| Walk-forward predictions (hourly, n+1) | 180 | 145 |
| Random walk RMSE (bp) | 128.4 | 133.7 |
| Best learned model, RMSE (bp) | lgbm_all 139.0 | ridge_all 140.2 |
| Best learned model, direction hit rate | 60.1% (p = 0.12) | 43.8% (p = 0.77) |
| Diebold-Mariano vs random walk | stat +1.20, p = 0.23 | stat +2.28, p = 0.02 |
| Ablation RMSE: price only → all features | 144.3 → 141.6 | 143.2 → 140.2 |
| Permutation test (sentiment shuffled 100×), p | 0.17 | 0.67 |
| Hold-out day (2026-12-02), hit rate | 70% over 30 predictions | 36% over 25 predictions |

**What this says.**
- At the one-hour horizon **no model beats a random walk out of sample** on either exchange. This is the honest result, and the position engine respects it: with no validated edge, every suggested position is Flat.
- Sentiment features do help *relative to a price-only model*. Adding social and news inputs lowers RMSE in the ablation on both exchanges, and in Hong Kong the shuffled-sentiment test puts the real features at p ≈ 0.17. That is a hint, not a significant effect.
- In Korea the learned models are significantly *worse* than a random walk (Diebold-Mariano p ≈ 0.02). Ten days of hourly bars is a small, regime-heavy sample: 25 Nov was a sharp sell-off with 13k Samsung posts in one day.

**Per-ticker snapshot** (full table in `data/processed/snapshot_20261202.csv` and the report):

| Exch | Ticker | Price | Mentions | Sentiment | Direction | n+1 forecast | Position | S1 / R1 |
|---|---|---|---|---|---|---|---|---|
| HK | 9988 Alibaba Group | 86.70 | 51 | -0.00 | Neutral | 86.59 (-0.13%) | Flat | 84.94 / 87.03 |
| HK | 0700 Tencent Holdings | 345.00 | 29 | +0.08 | Bullish | 344.33 (-0.19%) | Flat | 341.10 / 347.87 |
| HK | 1810 Xiaomi Corp | 24.92 | 22 | +0.06 | Bullish | 24.92 (-0.02%) | Flat | 24.66 / 25.34 |
| HK | 1211 BYD Company | 55.75 | 20 | +0.00 | Neutral | 56.17 (+0.75%) | Flat | 54.94 / 56.77 |
| HK | 3690 Meituan | 66.50 | 15 | +0.14 | Bullish | 65.52 (-1.49%) | Flat | 65.70 / 67.54 |
| KR | 005930 Samsung Electronics | 195,500 | 46,832 | -0.03 | Neutral | 195,728 (+0.12%) | Flat | 195,245 / 202,320 |
| KR | 000660 SK hynix | 1,291,000 | 43,088 | +0.03 | Neutral | 1,292,110 (+0.09%) | Flat | 1,266,793 / 1,319,193 |
| KR | 035420 NAVER Corp | 166,200 | 5,719 | -0.16 | Bearish | 166,442 (+0.15%) | Flat | 164,725 / 167,173 |
| KR | 005380 Hyundai Motor | 273,500 | 3,700 | -0.19 | Bearish | 273,900 (+0.15%) | Flat | 268,684 / 277,442 |
| KR | 373220 LG Energy Solution | 319,500 | 294 | -0.12 | Bearish | 319,782 (+0.09%) | Flat | 315,939 / 324,484 |

---

## What it produces

| File | Contents |
|---|---|
| `reports/report_<date>.html` | Visual report (opens offline). Per exchange: leaderboard sorted by mentions then sentiment, with direction; sentiment × buzz map; sentiment heatmap; per-ticker cards (price, support/resistance bands, sentiment, n+1 forecast, suggested position, top posts and headlines); model validation; method |
| `data/processed/snapshot_<date>.csv` | Per ticker: ticker, name, current price, mentions (by source), social / news / combined sentiment, direction, n+1 forecast, P(up), suggested position (side, size, entry, stop, target, R:R), S1/S2/R1/R2 |
| `data/processed/metrics.json` | Out-of-sample metrics for every model and baseline, ablation, Diebold-Mariano test, permutation test, hold-out, coverage, sentiment accuracy check |
| `data/processed/oos_predictions.parquet` | Every walk-forward prediction against the actual next-bar price |
| `data/processed/live_predictions.csv` | Live n+1 forecasts. `senti check` fills in the actual price once the bar has printed |

## Tickers and sources

| Exchange | Tickers | Social sources (Apify) | News |
|---|---|---|---|
| **HK** (HKEX) | 0700 Tencent · 9988 Alibaba · 3690 Meituan · 1810 Xiaomi · 1211 BYD | **LIHKG** 財經台 (threads + replies) · **Telegram** (6 Chinese-language finance channels) | Exa, English + Chinese queries |
| **KR** (KRX) | 005930 Samsung Elec · 000660 SK hynix · 373220 LG Energy Solution · 005380 Hyundai Motor · 035420 NAVER | **Naver Finance 종목토론실** · **Daum Finance stock board** | Exa, English + Korean queries |

Fields collected for every post: UTC timestamp, text, engagement (likes/reactions, dislikes, replies, views) and author id. The author follower count is only public on Telegram (channel subscribers). The forums don't expose followers, so there engagement alone sets a post's weight.

### Apify actors (for reproduction)

All scraping runs on Apify with two **official** actors. Our page logic lives in [`apify/`](apify/) and is sent as the actor input:

| Source | Actor ID | Page function | How |
|---|---|---|---|
| Telegram | `apify/cheerio-scraper` | [`apify/telegram_page.js`](apify/telegram_page.js) | Walks `t.me/s/<channel>` back 10 days (`?before=` paging): views, reactions, subscriber count |
| Naver | `apify/cheerio-scraper` | [`apify/naver_page.js`](apify/naver_page.js) | Discussion JSON API, offset paging, views / 공감 / 비공감 |
| Daum | `apify/cheerio-scraper` | [`apify/daum_page.js`](apify/daum_page.js) | Board list → each post (exact minute, body, 추천, 조회) |
| LIHKG | `apify/playwright-scraper` | [`apify/lihkg_page.js`](apify/lihkg_page.js) + [`lihkg_prenav.js`](apify/lihkg_prenav.js) | Real browser (Cloudflare); captures the site's own JSON for the 財經台 thread list and reply pages |

Every Apify run used is logged with its run ID in `data/raw/apify_runs.jsonl`. `senti scrape` starts fresh runs.

---

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (source .venv/bin/activate on macOS/Linux)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e .[dev]
copy .env.example .env            # then fill in APIFY_TOKEN and EXA_API_KEY
```

## Run

```bash
python -m senti run-all                      # scrape → ingest → score → features → train → snapshot → report
python -m senti run-all --skip-scrape        # rebuild from the archived posts + cached news (no Apify/Exa calls; prices re-read from Yahoo)
python -m senti check                        # later: score the live n+1 forecasts against actual prices
```

Each stage can also run alone: `scrape`, `backfill` (re-scrapes any series that hit its page cap, with parallel id-range chains), `ingest`, `score [--no-model]`, `features`, `train [--n-perm 100]`, `snapshot`, `report`, `check`. Tests: `pytest -q`. Tests that call the internet are marked `live` and skipped by default.

---

## How it works

```
Apify (cheerio / playwright) ─┐
Exa news ─────────────────────┼─► normalise (UTC) ─► clean · language · ticker match · spam/dup filter
Yahoo 60m + 1d bars ──────────┘            │
                                           ▼
                     sentiment = 0.6·model + 0.4·slang lexicon  (model alone where the lexicon finds nothing)
                                           ▼
        per-bar features: mentions, engagement-weighted & decayed sentiment, per-source sentiment,
        abnormal buzz (mention z-score), bull ratio, disagreement, news sentiment, social−news gap
                                           ▼
            walk-forward models + baselines ─► n+1 forecast, P(up) ─► position engine ─► report
```

**UTC alignment.** Every timestamp is converted to UTC. Exa items that carry a date but no time are placed at 23:59:59 UTC of that day, so they never reach bars of the same day. HK posts are HKT (UTC+8) and KR posts KST (UTC+9), parsed from each site's own format. A post belongs to the **first bar that closes strictly after it**. Posts made at lunch, after the close or on weekends therefore roll into the next session's first bar, and no feature can see information published after the price it is paired with. Tests cover the lunch break, the weekend, the exact-close boundary and look-ahead.

**Ticker matching.** Naver and Daum boards are per stock. Telegram and LIHKG text is matched against aliases, including slang such as 鵝廠 for Tencent and 삼전 for Samsung. Bare numeric codes ("700") only count with context (#700, 700.HK). Ambiguous names (小米) need a finance word nearby. LIHKG replies inherit their thread's ticker when the title names exactly one stock.

**Sentiment.**
- *Model:* `cardiffnlp/twitter-xlm-roberta-base-sentiment` for Chinese/Korean posts and `ProsusAI/finbert` for English news.
- *Lexicon:* hand-built retail-slang lexicons (~160 Cantonese/Chinese, ~115 Korean, ~90 English terms) with negation handling. Examples: 上車 / 坐艇 / 割韭菜 / 插水; 떡상 / 떡락 / 가즈아 / 손절 / 물렸다 / 줍줍.
- *Engagement weight:* `(1 + log1p(likes + 2·reposts + 0.01·views)) · (1 + 0.1·log1p(followers))`.

**Support / resistance (confluence engine).** Five independent level generators:
1. floor pivots;
2. 5-bar swing fractals, weighted by touches and recency;
3. volume-profile high-volume nodes;
4. round-number magnets;
5. **crowd levels**, the price targets retail traders type in their posts ("7만원 지지", "400撐", "目標價450"), weighted by engagement.

Candidates within 0.5 × ATR are merged, and a level's strength grows with the number of *different* methods that agree on it.

**Prediction.** Target: `y = ln(C[n+1] / C[n])` on 60-minute bars, with predicted price `C[n]·exp(ŷ)`. Models are pooled across the 5 stocks of each exchange. The candidates are a random walk, momentum, Ridge on price features only, Ridge plus social, Ridge plus news, Ridge on everything, a shallow LightGBM, and a logistic model for direction.

**Validation.**
- *Walk-forward:* expanding window over bar times. A model predicting at bar time *t* only trains on rows whose target had already printed one bar earlier (1-bar embargo).
- *Model choice and hold-out:* the model is chosen on the earlier out-of-sample rows, and the **last trading day is a hold-out** scored once with that choice.
- *Error units:* errors are in **basis points of return**, so HKD and KRW names are comparable.
- *Significance:* the Diebold-Mariano test is against the random walk. The permutation test shuffles all sentiment features 100× and re-runs the whole walk-forward, which answers whether sentiment carries real information.

**Position engine.**
- *Gate:* positions are only taken on an exchange where some learned model beat the random walk out of sample. Otherwise every ticker is *Flat*, and the forecast is logged only for the live check.
- *Long* when the forecast clears a 20 bp cost, P(up) ≥ 55% and the combined sentiment score does not disagree. *Short* is the mirror. Otherwise *Flat*.
- The stop sits beyond the nearest opposite level (−0.25 ATR) and the target is the next level in the trade's direction. A trade is skipped if reward/risk < 1.5.
- Size scales with confidence, capped at 10%.

## Limitations

- **Hong Kong coverage is thin.** LIHKG's finance board is dominated by US-stock talk and LIHKG search needs a login, so only a few dozen LIHKG posts name these five stocks; the Telegram channels supply most HK mentions. Each ticker's snapshot carries a `coverage_note` when a source has fewer than 5 posts.
- Engagement counts (views, likes) are as of scrape time, not as of each bar. They only enter through a log-scaled weight, but older posts have had longer to collect views.
- Ten days of social data gives about 50 hourly bars per stock. Every reported statistic should be read with that sample size in mind, which is why baselines and significance tests are shown next to every model.
- Yahoo's Korean hourly bars stop at 15:00 KST. The model therefore uses the 15:00 bar as `C[n]`, while the "current price" shown is the official 15:30 daily close.
- Daum's board is very quiet for some names: LG Energy Solution and NAVER had no posts in the window, so Naver carries most of the Korean signal.
- The Telegram channels are finance news-flash channels (high reach, exact subscriber counts) rather than chat groups. LIHKG supplies the raw retail voice for Hong Kong.
- Sentiment accuracy was spot-checked on a small hand-labelled sample (`data/labels/gold_sample.csv`, 42 posts). Accuracy is modest: about 50% on 3 classes, and only Korean beats the majority-class rate. Per-post sentiment is noisy, and its value is in aggregation.
- Significance tests average the cross-section per bar time (Diebold-Mariano on per-bar mean loss differentials; hit-rate p-values use one effective observation per bar), because the 5 stocks of an exchange move together.
- This is research code, not investment advice.

## Layout

```
apify/        page functions run inside the Apify actors
config/       settings.yaml (tickers, aliases, sources, caps) + slang lexicons
src/senti/    ingest/ · nlp/ · features/ · model/ · signals/ · report/ · pipeline.py · cli.py
tests/        pytest suite (time alignment, parsing, NLP, levels, models, report)
data/         raw/ (archived Apify output) · interim/ · processed/ · labels/
reports/      HTML reports written by `senti report`
docs/         brief, plan, roadmap
```
