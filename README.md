# HK & KR Retail Sentiment → n+1 Price Prediction

A Python pipeline that scrapes retail investor chatter about **5 Hang Seng (HKEX)** and **5 KOSPI (KRX)** stocks with **Apify**, adds recent news from **Exa**, scores sentiment with a multilingual model, a Cantonese/Korean retail-slang lexicon and a weakly supervised classifier (checked against labels), aligns everything to **UTC hourly price bars**, and predicts the **next bar's price (n+1)**. Predictions are scored with walk-forward out-of-sample validation, and each run's live forecasts are logged for `senti check` to score once the next bars print. The output is a self-contained visual report per exchange.

<!-- results:start -->
## Results (10-day window ending 02 Dec 2026 09:05 UTC)

_Generated from `data/processed/metrics.json` and the snapshot by `python -m senti readme`._

| | Hong Kong | Korea |
|---|---|---|
| Social posts matched to the 5 stocks | 743 (LIHKG 24, Telegram 719) | 100,207 (Naver 99,469, Telegram 353, Daum 200, Blind 185) |
| Exa news items | 144 | 139 |
| Sentiment accuracy on labels (scorer used) | 64.9% (combiner; majority class 41.1%; 112 labels) | 56.5% (weak supervision; majority class 38.1%; 147 labels) |
| Walk-forward predictions (hourly, n+1) | 180 | 145 |
| Random walk RMSE (bp) | 128.4 | 133.7 |
| Best learned model, RMSE (bp) | lgbm_all 132.0 | ridge_all 141.1 |
| Best learned model, direction hit rate | 61.3% (p = 0.12) | 44.5% (p = 0.77) |
| Diebold-Mariano vs random walk (+ = model worse) | stat +0.37, p = 0.712 | stat +2.05, p = 0.049 (significantly worse) |
| Ablation RMSE: price only → all features | 144.3 → 141.3 | 143.2 → 141.1 |
| Permutation test (sentiment shuffled), p | 0.04 | 0.71 |
| Hold-out day, hit rate | 59% over 30 predictions | 36% over 25 predictions |
| Edge test passed (positions enabled) | no | no |
| Next-session model RMSE (bp) | ridge_all 438.8 vs random walk 376.8 (20 forecasts, 4 days) | ridge_all 489.8 vs random walk 384.3 (20 forecasts, 4 days) |
| Direction vote replayed on past days | 61% over 18 calls (p = 0.50) | 31% over 16 calls (p = 0.94) |

**Per-ticker snapshot** (full table in `data/processed/snapshot_<date>.csv` and the report):

| Exch | Ticker | Price | Mentions | Sentiment | Direction (vote) | n+1 forecast | Position | S1 / R1 |
|---|---|---|---|---|---|---|---|---|
| HK | 9988 Alibaba Group | 86.70 | 233 | +0.02 | Bullish | 86.48 (-0.25%) | Flat | 84.94 / 86.85 |
| HK | 0700 Tencent Holdings | 345.00 | 153 | +0.04 | Neutral | 342.25 (-0.80%) | Flat | 344.98 / 351.36 |
| HK | 1810 Xiaomi Corp | 24.92 | 151 | -0.03 | Bearish | 24.97 (+0.20%) | Flat | 24.29 / 25.13 |
| HK | 3690 Meituan | 66.50 | 107 | +0.14 | Bullish | 65.71 (-1.19%) | Flat | 65.68 / 67.49 |
| HK | 1211 BYD Company | 55.75 | 99 | -0.03 | Bearish | 55.90 (+0.26%) | Flat | 54.94 / 56.68 |
| KR | 005930 Samsung Electronics | 195,500 | 46,996 | +0.19 | Bullish | 195,224 (+0.11%) | Flat | 195,245 / 202,320 |
| KR | 000660 SK hynix | 1,291,000 | 43,250 | +0.20 | Bullish | 1,284,374 (+0.11%) | Flat | 1,266,805 / 1,319,188 |
| KR | 035420 NAVER Corp | 166,200 | 5,732 | +0.06 | Bullish | 166,592 (+0.12%) | Flat | 164,725 / 167,173 |
| KR | 005380 Hyundai Motor | 273,500 | 3,746 | +0.04 | Bullish | 271,806 (+0.11%) | Flat | 268,684 / 277,442 |
| KR | 373220 LG Energy Solution | 319,500 | 483 | +0.01 | Neutral | 320,377 (+0.12%) | Flat | 315,939 / 324,484 |
<!-- results:end -->

**What this says.**
- At the one-hour horizon **no learned model passes the edge test** (beat the random walk before the hold-out, significantly on a Diebold-Mariano test, and not lose on the hold-out day). The position engine respects that: every suggested position is Flat and forecasts are only logged for the live check.
- Does sentiment add anything over price alone? In Hong Kong, shuffling the sentiment features makes the model worse (permutation p ≈ 0.04), and the ablation RMSE falls slightly when they are added. So the features carry *some* timing information, but not enough for the model to beat a random walk. In Korea there is no such sign (p ≈ 0.71). The direction vote, replayed over past days, is no better than a coin flip on either exchange.
- Ten days of hourly bars is a small, regime-heavy sample (25 Nov was a sharp sell-off with 13k Samsung posts in one day). Every figure sits next to its baseline and its significance test for that reason.

---

## What it produces

| File | Contents |
|---|---|
| `reports/report_<date>.html` | Visual report (opens offline). Per exchange: leaderboard sorted by mentions then sentiment, with direction; sentiment × buzz map; sentiment heatmap; per-ticker cards (price, support/resistance bands with touch odds, sentiment, direction vote, crowd positioning, n+1 and next-session forecasts, suggested position, top posts and headlines); model validation; "Does chatter lead price?" (lead/lag and buzz-spike event study); method |
| `data/processed/snapshot_<date>.csv` | Per ticker: ticker, name, current price, mentions (by source), social / news / combined sentiment, direction, n+1 forecast, P(up), suggested position (side, size, entry, stop, target, R:R), S1/S2/R1/R2 |
| `data/processed/metrics.json` | Out-of-sample metrics for every model and baseline, ablation, Diebold-Mariano test, permutation test, hold-out, edge test, next-session model, direction-vote replay, coverage, sentiment accuracy check |
| `data/processed/leadlag.json`, `events.json` | Lead/lag cross-correlations and the buzz-spike event study |
| `data/processed/oos_predictions.parquet` | Every walk-forward prediction against the actual next-bar price |
| `data/processed/live_predictions.csv` | Live n+1 forecasts. `senti check` fills in the actual price once the bar has printed |

## Tickers and sources

| Exchange | Tickers | Social sources (Apify) | News |
|---|---|---|---|
| **HK** (HKEX) | 0700 Tencent · 9988 Alibaba · 3690 Meituan · 1810 Xiaomi · 1211 BYD | **LIHKG** 財經台 (threads + replies) · **Telegram** (9 Chinese-language finance channels incl. AAStocks, HKET, HKEJ) | Exa, English + Chinese queries |
| **KR** (KRX) | 005930 Samsung Elec · 000660 SK hynix · 373220 LG Energy Solution · 005380 Hyundai Motor · 035420 NAVER | **Naver Finance 종목토론실** · **Telegram** (8 Korean market channels) · **Daum Finance stock board** · **Blind** company boards (verified employees: insider mood) | Exa, English + Korean queries |

Fields collected for every post: UTC timestamp, text, engagement (likes/reactions, dislikes, replies, views) and author id. The author follower count is only public on Telegram (channel subscribers). The forums don't expose followers, so there engagement alone sets a post's weight.

### Apify actors (for reproduction)

All scraping runs on Apify with two **official** actors. Our page logic lives in [`apify/`](apify/) and is sent as the actor input:

| Source | Actor ID | Page function | How |
|---|---|---|---|
| Telegram | `apify/cheerio-scraper` | [`apify/telegram_page.js`](apify/telegram_page.js) | Walks `t.me/s/<channel>` back 10 days (`?before=` paging): views, reactions, subscriber count |
| Naver | `apify/cheerio-scraper` | [`apify/naver_page.js`](apify/naver_page.js) | Discussion JSON API, offset paging, views / 공감 / 비공감 |
| Daum | `apify/cheerio-scraper` | [`apify/daum_page.js`](apify/daum_page.js) | Board list → each post (exact minute, body, 추천, 조회) |
| LIHKG | `apify/playwright-scraper` | [`apify/lihkg_page.js`](apify/lihkg_page.js) + [`lihkg_prenav.js`](apify/lihkg_prenav.js) | Real browser (Cloudflare); captures the site's own JSON for the 財經台 thread list and reply pages |
| Blind | `apify/cheerio-scraper` | [`apify/blind_page.js`](apify/blind_page.js) | Company board list → each post's schema.org data (time, likes, comments, author's employer) |
| Moomoo (off) | `apify/cheerio-scraper` | [`apify/moomoo_page.js`](apify/moomoo_page.js) | Per-stock community JSON (no login). Works from a home connection but returned 0 items from Apify's servers, so it is disabled in `config/settings.yaml` |

A page that should have data but comes back empty throws, so Apify retries it and records a failure instead of silently cutting the series short; `backfill` re-walks series that hit a page cap or start late.

Every Apify run used is logged with its run ID in `data/raw/apify_runs.jsonl`. `senti scrape` starts fresh runs.

---

## Setup

Python 3.12 (3.11+ works). Every package is pinned; `requirements-lock.txt` is the exact environment of the published run.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (source .venv/bin/activate on macOS/Linux)
pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip install -e . --no-deps
copy .env.example .env            # then fill in APIFY_TOKEN and EXA_API_KEY (only needed to scrape again)
```

## Reproducing the published results

| What | Command | Needs | Result |
|---|---|---|---|
| Test suite | `pytest -q` | nothing | 210 tests pass; no network |
| The report, exactly | `python -m senti report` | nothing (reads the committed `data/processed/`) | the same `reports/report_20261202.html` |
| README results table | `python -m senti readme` | nothing | regenerated from `metrics.json` and the snapshot |
| Models, levels, snapshot, lead/lag from the processed posts | `python -m senti features` → `train` → `analysis` → `snapshot` → `report` | the local `data/interim/` of the run | byte-identical `metrics.json`, snapshot, `leadlag.json`, `events.json` and report (checked: all models and tests are seeded; only the live log's `made_at_utc` changes) |
| The whole run from scratch | `python -m senti run-all --as-of 2026-12-02T09:05Z` | Apify + Exa keys | the same 10-day window, re-scraped; see below |

The raw scraped posts (`data/raw/`, `data/interim/`) are third-party user content and are not in the repository, so a from-scratch run re-scrapes the same window. Expect close but not identical numbers:
- posts deleted since 2 Dec are gone, and like/view counts keep growing;
- Naver and Telegram are paged from newest to oldest, so a much later run has to page past newer posts first (raise the page caps in `config/settings.yaml` if a cap warning appears);
- Exa search results can change.

Prices come from Yahoo for the same dates, and the sentiment models are pinned to exact Hugging Face commits (`src/senti/nlp/sentiment.py`).

## Run

```bash
python -m senti run-all                      # scrape → ingest → score → features → train → snapshot → report
python -m senti run-all --skip-scrape        # rebuild from the archived posts + cached news (no Apify/Exa calls; prices re-read from Yahoo)
python -m senti check                        # later: score the live n+1 forecasts against actual prices
python -m senti readme                       # regenerate the README results block from metrics.json
```

Each stage can also run alone: `scrape`, `backfill` (re-scrapes any series that hit its page cap, with parallel id-range chains), `ingest`, `score [--no-model]`, `features`, `train [--n-perm 100]`, `analysis` (lead/lag and event study), `snapshot`, `report`, `check`, `readme`. Tests: `pytest -q`. Tests that call the internet are marked `live` and skipped by default.

---

## How it works

```
Apify (cheerio / playwright) ─┐
Exa news ─────────────────────┼─► normalise (UTC) ─► clean · language · ticker match · spam/dup filter
Yahoo 60m + 1d bars ──────────┘            │
                                           ▼
      sentiment: multilingual model · slang lexicon · weak-supervision classifier ─► best scorer on labels
                                           ▼
        per-bar features: mentions, engagement-weighted & decayed sentiment,
        abnormal buzz (mention z-score), bull ratio, disagreement, news sentiment, social−news gap
                                           ▼
            walk-forward models + baselines ─► n+1 forecast, P(up) ─► position engine ─► report
```

**UTC alignment.** Every timestamp is converted to UTC. Exa items that carry a date but no time are placed at 23:59:59 UTC of that day, so they never reach bars of the same day. HK posts are HKT (UTC+8) and KR posts KST (UTC+9), parsed from each site's own format. A post belongs to the **first bar that closes strictly after it**. Posts made at lunch, after the close or on weekends therefore roll into the next session's first bar, and no feature can see information published after the price it is paired with. Tests cover the lunch break, the weekend, the exact-close boundary and look-ahead.

**Ticker matching.** Naver and Daum boards are per stock. Telegram and LIHKG text is matched against aliases, including slang such as 鵝廠 for Tencent and 삼전 for Samsung. Bare numeric codes ("700") only count with context (#700, 700.HK). Ambiguous names (小米) need a finance word nearby. LIHKG replies inherit their thread's ticker when the title names exactly one stock.

**Sentiment.** Each post gets three scores in [−1, 1]:
- *Multilingual model:* `cardiffnlp/twitter-xlm-roberta-base-sentiment`.
- *Lexicon:* hand-built retail-slang lexicons (~160 Cantonese/Chinese, ~115 Korean, ~90 English terms) with negation handling. Examples: 上車 / 坐艇 / 割韭菜 / 插水; 떡상 / 떡락 / 가즈아 / 손절 / 물렸다 / 줍줍.
- *Weak supervision:* a character n-gram TF-IDF + logistic regression per exchange, trained on scraped posts the lexicon labels confidently (labelled posts and their re-posted copies are excluded). Posts it trained on get out-of-fold scores, so they are scored like unseen posts.
- *Choice of scorer:* 259 labelled posts (`data/labels/gold.csv`) fit a logistic-regression combiner of the three scores, checked by repeated stratified cross-validation. Per exchange the scorer used is whichever of the combiner and the single scores is most accurate on the labels. Accuracy is also reported re-weighted to the mix of sources actually scored, with the share of scored posts whose source is represented in the labels.
- *News:* finance models per article language: `ProsusAI/finbert` (en), `yiyanghkust/finbert-tone-chinese` (zh), `snunlp/KR-FinBert-SC` (ko).
- *Engagement weight:* `(1 + log1p(likes + 2·reposts + 0.01·views)) · (1 + 0.1·log1p(followers))`.

**Support / resistance (confluence engine).** Five independent level generators:
1. floor pivots;
2. 5-bar swing fractals, weighted by touches and recency;
3. volume-profile high-volume nodes;
4. round-number magnets;
5. **crowd levels**, the price targets retail traders type in their posts ("7만원 지지", "400撐", "目標價450"), weighted by engagement.

If fewer than two levels survive on a side, the list is padded with ATR multiples (shown as an "atr" source).

Candidates within 0.5 × ATR are merged, and a level's strength grows with the number of *different* methods that agree on it.

**Prediction.** Target: `y = ln(C[n+1] / C[n])` on 60-minute bars, with predicted price `C[n]·exp(ŷ)`. Models are pooled across the 5 stocks of each exchange. The candidates are a random walk, momentum, Ridge on price features only, Ridge plus social, Ridge plus news, Ridge on everything, a shallow LightGBM, and a logistic model for direction.

**Live check.** Each run logs the n+1 forecast from the bar the model last saw (its close and time). `senti check` fills in the next bar's close; zero moves are not scored, as in the backtest.

**Validation.**
- *Walk-forward:* expanding window over bar times. A model predicting at bar time *t* only trains on rows whose target had already printed one bar earlier (1-bar embargo).
- *Model choice and hold-out:* the model is chosen on the earlier out-of-sample rows, and the **last trading day is a hold-out** scored once with that choice (walk-forward refits still use its earlier bars, as they would live).
- *Error units:* errors are in **basis points of return**, so HKD and KRW names are comparable.
- *Significance:* the Diebold-Mariano test is against the random walk. The permutation test shuffles all sentiment features 100× and re-runs the whole walk-forward, which answers whether sentiment carries real information.
- *Lead/lag:* cross-correlation of sentiment changes with returns at ±6 bars, per source, against a family-wise noise level (95th percentile of the maximum over all lags under circular shifts), plus an event study of buzz spikes.

**Per-ticker dossier.** Besides price, sentiment, forecast, position and levels, each ticker carries:
- *Direction vote:* social mood, 24h mood trend and crowd buy/sell intent (one group, since they read the same posts), news tone, the next-hour and next-session models (counted only if they pass the edge test) and the 5-session price trend. A call needs a net margin of two groups. The vote is replayed over past days of the window and its hit rate is reported.
- *Crowd positioning:* stated buy/sell intent, holders who say they are trapped, the crowd's quoted cost basis (평단 / 成本) and its P&L at the current price, Naver posts from verified holders, and Blind posts from the company's own employees.
- *Touch odds:* the chance each support/resistance level is touched within 1 and 5 sessions under a driftless random walk (reflection principle).

**Edge test and position engine.**
- *Gate:* positions are only taken when the learned model that would trade (a) beat the random walk on the rows before the hold-out, (b) is significantly better on a Diebold-Mariano test (Harvey-Leybourne-Newbold small-sample correction, 5%), and (c) did not lose to the random walk on the hold-out day. Otherwise every ticker is *Flat*, and the forecast is logged only for the live check.
- *Long* when the forecast clears a 20 bp cost, P(up) ≥ 55% and the combined sentiment score does not disagree. *Short* is the mirror. Otherwise *Flat*.
- The stop sits beyond the nearest opposite level (−0.25 ATR) and the target is the next level in the trade's direction. A trade is skipped if reward/risk < 1.5.
- Size scales with confidence, capped at 10%.

## Limitations

- **Hong Kong coverage is thin.** LIHKG's finance board is dominated by US-stock talk and LIHKG search needs a login, so only a few dozen LIHKG posts name these five stocks; the Telegram channels supply most HK mentions. Each ticker's snapshot carries a `coverage_note` when a source has fewer than 5 posts.
- Engagement counts (views, likes) are as of scrape time, not as of each bar. They only enter through a log-scaled weight, but older posts have had longer to collect views.
- Ten days of social data gives about 50 hourly bars per stock. Every reported statistic should be read with that sample size in mind, which is why baselines and significance tests are shown next to every model.
- Yahoo's Korean hourly bars stop at 15:00 KST. The model therefore uses the 15:00 bar as `C[n]`, while the "current price" shown is the official 15:30 daily close.
- Daum's board is very quiet for some names, and Blind's company boards mix stock talk with workplace talk, so Naver carries most of the Korean signal.
- The Telegram channels are finance news-flash channels (high reach, exact subscriber counts) rather than chat groups. LIHKG supplies the raw retail voice for Hong Kong. Moomoo's community would add real HK retail posts but its feed did not answer Apify's servers.
- Sentiment accuracy on 3 classes is modest (see the results table). The labels over-represent LIHKG and Daum relative to what is scored, and Telegram (KR) and Blind have no labels yet, so the report also shows a re-weighted accuracy and the share of scored posts the labels cover. Per-post sentiment is noisy; its value is in aggregation.
- The direction vote's replay uses only the signals that can be rebuilt for past days (social mood, news tone, price trend).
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
docs/         the assignment brief
```
