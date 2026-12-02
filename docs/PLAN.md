# HK + KR Social Sentiment Price Prediction — Implementation Plan

**Timeline:** built in **one day**. The hour blocks are in [ROADMAP.md](ROADMAP.md).

**Goal:** A reproducible Python pipeline that scrapes retail chatter (2 social sources per exchange via Apify) and news (Exa) for 5 HKEX and 5 KRX stocks over the last 10 days, scores sentiment, aligns everything to UTC price bars, predicts the price at n+1 with walk-forward out-of-sample validation, and publishes a visual per-exchange report.

**Architecture:** Five stages, each reading and writing Parquet in `data/`: **ingest → score → features → model → report**. Every stage is a CLI command and can run on its own. `run-all` chains them. Scraping runs on the Apify platform: Apify's generic Cheerio and Playwright scrapers, driven by page functions we keep in `apify/`, so we own the scraping code. News comes from the Exa API. Prices come from Yahoo Finance.

**Tech Stack:** Python 3.12 · `apify-client` · `exa-py` · `yfinance` · `pandas` + `pyarrow` · `transformers` + `torch` (CPU) · `scikit-learn` · `lightgbm` · `plotly` + `jinja2` · `typer` · `pyyaml` · `python-dotenv` · `pytest`

**Spec:** [docs/BRIEF.md](BRIEF.md) · Roadmap: [docs/ROADMAP.md](ROADMAP.md) · Inputs needed from you: [user.md](../user.md)

---

## 0. Scope decisions (defaults — confirm in user.md)

| Decision | Default | Why |
|---|---|---|
| Exchanges | **HKEX** (Hang Seng) and **KRX** (KOSPI) | Title says Hang Seng; source list covers HK and KR |
| HK tickers | 0700 Tencent · 9988 Alibaba · 3690 Meituan · 1810 Xiaomi · 1211 BYD | Most retail chatter, all Hang Seng constituents |
| KR tickers | 005930 Samsung Elec · 000660 SK hynix · 373220 LG Energy Sol · 005380 Hyundai Motor · 035420 NAVER | Largest and most discussed on Naver boards |
| HK social sources | **Telegram** (HK stock channels) + **LIHKG** (財經台 / thread search) | Both reachable through Apify; fallback: AAStocks comments |
| KR social sources | **Naver 종목토론실** + **Daum Finance 토론** | Per-ticker boards, so no ticker-matching ambiguity; fallback: KR Telegram channels |
| News | Exa `search_and_contents`, category `news`, last 10 days, English + native-language queries | Required by the brief |
| n+1 | **Primary: next 60-min bar close.** Secondary: next trading-day close | 10 days of daily bars is ~8 rows per ticker, too few to model. Hourly gives about 60 per ticker |
| Position | Model-derived **suggested position** (Long / Short / Flat + size + stop/target). Your real holdings are optional (`positions.csv`) | "Position if any" |

## 1. Global Constraints

- Python **3.12**. One command reproduces everything: `python -m senti run-all`.
- **All social scraping goes through Apify** (actors run on the Apify platform and results are read from Apify datasets). **All news goes through Exa.** Prices come from Yahoo Finance (not a sentiment source).
- **2 exchanges × 5 tickers**, **≥ 2 social sources per exchange** + Exa news.
- Social and news window = **last 10 calendar days** before the run's `as_of` timestamp.
- Every stored timestamp is **tz-aware UTC**. Source local zones: HKT = UTC+8, KST = UTC+9 (neither uses DST).
- **No look-ahead:** features for bar *n* use only records with `ts_utc < bar_close_utc(n)`. Target = close of the next *trading* bar *n+1*.
- Secrets live only in `.env` (`APIFY_TOKEN`, `EXA_API_KEY`). `.env` is git-ignored and `.env.example` is committed.
- Raw scrape output is saved untouched in `data/raw/<source>/<run_id>.jsonl` so every later stage can be re-run offline.
- No tool or code-generation attribution anywhere: no "created with/by" notes and no co-author or co-developed lines, whether in files, comments, docstrings, the report, commit messages (no `Co-Authored-By` trailers) or package metadata. The author field is your name only.
- Report is a single self-contained HTML file: `reports/report_<as_of>.html`.

## 2. Architecture

```
            ┌──────────── Apify platform ────────────┐
 config/    │ cheerio-scraper  → Telegram t.me/s/…   │
 settings → │ cheerio-scraper  → Naver board (EUC-KR)│ ─┐
  .yaml     │ playwright-scraper→ LIHKG / Daum JSON  │  │ raw JSONL
            └────────────────────────────────────────┘  │
 Exa API  ───────────────── news ───────────────────────┤
 yfinance ───────────────── 60m + 1d bars ──────────────┤
                                                        ▼
  normalize → posts.parquet / news.parquet / bars.parquet   (UTC)
        ▼
  clean · dedupe · language · ticker-match · spam filter
        ▼
  sentiment ensemble (finance model per language + slang lexicon)  → scored_posts.parquet
        ▼
  bar features (mentions, weighted sentiment, decay, divergence) + technicals + S/R levels
        ▼
  walk-forward train / ablation / baselines  → predictions.parquet, metrics.json
        ▼
  ticker snapshot + position engine + live n+1 check
        ▼
  reports/report_<as_of>.html  (per-exchange leaderboard, charts, validation)
```

## 3. File Structure

```
.
├─ pyproject.toml              # deps + `senti` console script
├─ .env.example                # APIFY_TOKEN=, EXA_API_KEY=
├─ config/
│  ├─ settings.yaml            # exchanges, tickers, aliases, sources, windows, thresholds
│  └─ lexicons/{zh_hk,ko,en}.yaml   # slang → polarity weights
├─ apify/                      # page functions (JS) run inside Apify generic scrapers
│  ├─ telegram_page.js
│  ├─ naver_board_page.js
│  ├─ lihkg_page.js
│  └─ daum_page.js
├─ src/senti/
│  ├─ config.py                # load settings.yaml + .env → Settings dataclass
│  ├─ timeutils.py             # UTC parsing, session calendars, bar assignment
│  ├─ schemas.py               # Post, NewsItem, Bar column contracts + validators
│  ├─ storage.py               # parquet read/write, run_id, raw JSONL archive
│  ├─ ingest/
│  │  ├─ apify_runner.py       # run actor, poll, fetch dataset, archive raw
│  │  ├─ telegram.py  lihkg.py  naver.py  daum.py   # raw item → Post
│  │  ├─ news_exa.py           # Exa queries → NewsItem
│  │  └─ prices.py             # yfinance 60m + 1d → Bar
│  ├─ nlp/
│  │  ├─ clean.py              # strip urls/emoji noise, normalise width, dedupe hash
│  │  ├─ lang.py               # script-based language id (Hangul / CJK / Latin)
│  │  ├─ tickers.py            # alias matching with precision rules
│  │  ├─ lexicon.py            # slang lexicon scorer
│  │  └─ sentiment.py          # model ensemble → score ∈ [-1, 1], confidence
│  ├─ features/
│  │  ├─ aggregate.py          # posts/news → per (ticker, bar) sentiment features
│  │  ├─ technical.py          # returns, RSI, ATR, volume z-score
│  │  └─ levels.py             # support/resistance confluence engine
│  ├─ model/
│  │  ├─ dataset.py            # join features + target, no-leak checks
│  │  ├─ cv.py                 # walk-forward splits with embargo
│  │  ├─ train.py              # baselines + models + ablation
│  │  └─ evaluate.py           # metrics, DM test, permutation test, live check
│  ├─ signals/position.py      # Long/Short/Flat, size, stop, target, R:R
│  ├─ report/
│  │  ├─ build.py              # assemble context, plotly figures
│  │  └─ templates/report.html.j2
│  └─ cli.py                   # ingest | score | features | train | predict | check | report | run-all
├─ tests/                      # pytest, fixtures in tests/fixtures/*.json
├─ data/{raw,interim,processed}/   # git-ignored
└─ reports/
```

## 4. Data Contracts

**Post** (`data/interim/posts.parquet`)
`post_id:str` (source-unique) · `source:{telegram,lihkg,naver,daum,aastocks}` · `exchange:{HK,KR}` · `ticker:str|null` · `text:str` · `lang:{zh,ko,en,other}` · `ts_utc:datetime64[ns,UTC]` · `likes:int` · `dislikes:int|null` · `replies:int|null` · `reposts:int|null` (Telegram forwards) · `views:int|null` · `author_id:str|null` · `author_followers:int|null` · `url:str` · `scraped_at_utc` · `run_id`

Follower data by source: Telegram has the channel subscriber count. Naver, Daum and LIHKG have no public follower counts, so `author_followers` stays null and the weighting falls back to engagement only (documented in the report's limitations).

**NewsItem** (`news.parquet`): `news_id, ticker, exchange, title, text, url, domain, ts_utc, exa_score, lang`

**Bar** (`bars.parquet`): `ticker, exchange, interval{60m,1d}, open_utc, close_utc, o,h,l,c,v`

**ScoredPost** = Post + `sent_model:float, sent_lexicon:float, sent:float∈[-1,1], sent_conf:float, is_spam:bool, dup_of:str|null, bar_close_utc`

---

## 5. Tasks

Each task ends with green tests and a commit. Commit messages describe the change only.

### Task 0 — Scaffold, config, secrets

**Files:** `pyproject.toml`, `.gitignore`, `.env.example`, `config/settings.yaml`, `src/senti/config.py`, `tests/test_config.py`
**Produces:** `load_settings(path="config/settings.yaml") -> Settings` with `.exchanges: dict[str, Exchange]`, where `Exchange` has `.tz: str`, `.tickers: list[Ticker]` and `.sources: list[str]`, and `Ticker` has `.symbol` ("0700"), `.yf` ("0700.HK"), `.name`, `.aliases: list[str]`. Also `.window_days: int = 10`, `.apify_token`, `.exa_key`.

- [ ] `git init`, create the venv, `pip install -e .[dev]`
- [ ] Test `test_settings_has_two_exchanges_five_tickers_each`: `len(s.exchanges)==2`, every exchange has exactly 5 tickers and ≥ 2 sources
- [ ] Test `test_missing_token_raises_clear_error`: no `APIFY_TOKEN` → `ConfigError` whose message mentions `.env`
- [ ] Implement, run `pytest -q` (expect PASS), commit `chore: project scaffold and settings`

### Task 1 — Time alignment (UTC + sessions + bar assignment)

**Files:** `src/senti/timeutils.py`, `tests/test_timeutils.py`
**Produces:**
- `to_utc(value: str|int|datetime, source_tz: str) -> pd.Timestamp` (handles naive local strings, epoch seconds and ISO with offset)
- `assign_bar(ts_utc: pd.Series, bars: pd.DataFrame) -> pd.Series[close_utc]`: the first bar whose `close_utc > ts` (posts made after hours, at lunch or on weekends roll into the next session's first bar)

- [ ] Test `test_naver_kst_naive_to_utc`: `to_utc("2026.11.30 10:15", "Asia/Seoul") == Timestamp("2026-11-30 01:15Z")`
- [ ] Test `test_lunch_break_post_rolls_to_1300_bar` (HK 12:30 HKT → bar closing 14:00 HKT)
- [ ] Test `test_weekend_post_rolls_to_monday_first_bar`
- [ ] Test `test_post_exactly_at_close_goes_to_next_bar` (boundary: `ts == close` is **not** in that bar)
- [ ] Implement with `pd.merge_asof(direction="forward", allow_exact_matches=False)`, run tests, commit

### Task 2 — Apify runner + Telegram source

**Files:** `src/senti/ingest/apify_runner.py`, `apify/telegram_page.js`, `src/senti/ingest/telegram.py`, `tests/fixtures/telegram_item.json`, `tests/test_telegram.py`
**Produces:**
- `run_actor(actor_id: str, run_input: dict, label: str) -> list[dict]`: starts the run, waits, returns the dataset items and archives raw JSONL
- `normalize_telegram(items: list[dict], channel_meta: dict[str,int]) -> pd.DataFrame[Post]`

Approach: `apify/cheerio-scraper` on `https://t.me/s/<channel>?q=<alias>` and paginate with `?before=<msg_id>` until the post date falls outside the window. The page function extracts `data-post`, `time[datetime]` (ISO with offset), message text, `.tgme_widget_message_views` ("1.2K" → 1200), reactions and the forward source. A separate request for the channel header gives the subscriber count, stored as `author_followers`.

- [ ] Test `test_views_suffix_parsing`: "1.2K"→1200, "3M"→3_000_000, "845"→845
- [ ] Test `test_normalize_telegram_schema`: fixture → all Post columns present, `ts_utc` tz=UTC, `source=="telegram"`
- [ ] Test `test_runner_archives_raw` (mock the client): writes `data/raw/telegram/<run_id>.jsonl`
- [ ] Live smoke test (marked `@pytest.mark.live`): 1 channel, 1 page, returns ≥ 1 item
- [ ] Commit

### Task 3 — HK second source: LIHKG (fallback AAStocks)

**Files:** `apify/lihkg_page.js`, `src/senti/ingest/lihkg.py`, fixtures, `tests/test_lihkg.py`
**Produces:** `normalize_lihkg(items) -> DataFrame[Post]`. Each thread title and each reply becomes one Post; likes = `like_count`, dislikes = `dislike_count`, replies = `no_of_reply`.

Approach: `apify/playwright-scraper` with Apify Proxy (LIHKG sits behind Cloudflare). Load the 財經台 listing and the keyword search for each alias, capture the site's own JSON responses in the page function, and paginate until outside the window. The **source spike (block 2)** decides whether LIHKG works. If it fails, the same adapter shape is used for AAStocks per-stock comments.

- [ ] Test `test_lihkg_epoch_to_utc` (create_time is epoch seconds)
- [ ] Test `test_reply_and_thread_both_become_posts`
- [ ] Commit

### Task 4 — KR sources: Naver 종목토론실 + Daum

**Files:** `apify/naver_board_page.js`, `apify/daum_page.js`, `src/senti/ingest/naver.py`, `src/senti/ingest/daum.py`, fixtures, tests
**Produces:** `normalize_naver(items, ticker) -> DataFrame[Post]`, `normalize_daum(items, ticker) -> DataFrame[Post]`

Approach (Naver): `apify/cheerio-scraper` on `finance.naver.com/item/board.naver?code=<code>&page=<n>`, with forced **EUC-KR** decoding. The list row gives date, title, author (masked), 조회 (views), 공감 (likes) and 비공감 (dislikes). Fetch the post body (`board_read.naver`) for at most `max_bodies_per_ticker` (config, default 300) top-engagement posts. Every other post is scored on its title. Stop paginating once the dates leave the window, with a hard page cap per ticker (config).
Daum: the source spike checks the discussion endpoint. If it is blocked, the source switches to KR Telegram channels, reusing the Task 2 code and changing config only.

- [ ] Test `test_naver_row_parsing`: fixture row → views/likes/dislikes as ints, KST → UTC
- [ ] Test `test_naver_stops_outside_window` (pagination stop function returns True for a page whose newest date is older than the window)
- [ ] Test `test_ticker_fixed_by_board` (no alias matching needed: ticker = board code)
- [ ] Commit

### Task 5 — Exa news

**Files:** `src/senti/ingest/news_exa.py`, `tests/test_news_exa.py`
**Produces:** `fetch_news(ticker: Ticker, start_utc, end_utc, n: int = 25) -> DataFrame[NewsItem]`

Approach: for each ticker, send 2 queries: English (`"<name> stock"`) and native (`"騰訊 股價"`, `"삼성전자 주가"`). Use `exa.search_and_contents(..., category="news", start_published_date=..., text={"max_characters": 3000}, highlights=True)`, dedupe by URL and by title similarity, and keep `exa_score`.

- [ ] Test (mocked client) `test_news_dedup_by_url_and_title`
- [ ] Test `test_news_without_date_is_dropped_and_counted`
- [ ] Commit

### Task 6 — Prices

**Files:** `src/senti/ingest/prices.py`, `tests/test_prices.py`
**Produces:** `fetch_bars(tickers, interval: Literal["60m","1d"], lookback_days: int) -> DataFrame[Bar]`, `current_price(ticker) -> float`

Approach: `yfinance.download(..., interval="60m", period="60d")`, converted to UTC with `close_utc = open_utc + bar length`. The last partial bar is dropped. Prices go back **60 days** (longer than the sentiment window) for technicals and S/R.

- [ ] Test `test_partial_last_bar_dropped`
- [ ] Test `test_hk_and_kr_bars_are_utc_and_monotonic`
- [ ] Commit

### Task 7 — Text processing: clean, language, ticker match, spam

**Files:** `src/senti/nlp/{clean,lang,tickers}.py`, `tests/test_nlp.py`
**Produces:** `clean(text) -> str` · `detect_lang(text) -> str` · `match_tickers(text, exchange) -> list[str]` · `flag_spam(df) -> df` (with `is_spam`, `dup_of`)

Rules: a numeric alias such as "700" only matches with context ("0700", "700.HK", "#700", "騰訊700"). Ambiguous words (小米 as food, 삼성 alone) need a co-occurring finance term. Telegram forwards of the same text collapse into one post with summed engagement. Spam = link-only posts, near-duplicates (normalized-text hash), or an author posting more than N times an hour.

- [ ] Test `test_numeric_alias_needs_context`: "I paid 700 dollars" → []; "0700 升" → ["0700"]
- [ ] Test `test_tencent_slang_alias`: "鵝廠今日勁升" → ["0700"]
- [ ] Test `test_samsung_short_alias`: "삼전 가즈아" → ["005930"]
- [ ] Test `test_forward_duplicates_collapse`
- [ ] Commit

### Task 8 — Sentiment engine

**Files:** `src/senti/nlp/{lexicon,sentiment}.py`, `config/lexicons/*.yaml`, `data/labels/gold_<exchange>.csv`, `tests/test_sentiment.py`
**Produces:** `score(df: DataFrame[Post]) -> DataFrame[ScoredPost]`

Approach (sized for one day): a model plus a lexicon.
- English news: `ProsusAI/finbert`
- zh / Cantonese / ko social posts: one multilingual model (`cardiffnlp/twitter-xlm-roberta-base-sentiment`)
- model score = P(pos) − P(neg)
- If a model download fails, the lexicon-only path still runs (`--no-model`)

**Slang lexicon layer.** Generic models miss retail slang:
- Cantonese: 升/跌, 爆升, 插水, 割韭菜, 摸頂, 抄底, 坐艇, 上車, 落車
- Korean: 떡상/떡락, 가즈아, 존버, 풀매수, 손절, 물렸다, 개미털기
- Emoji: 🚀📈 vs 📉💀

The lexicon handles negation ("唔會升", "안 오른다").
`sent = clip(0.6·model + 0.4·lexicon, -1, 1)`. The lexicon weighs more than usual because slang carries most of the retail signal.
**Validation:** hand-check 30 posts per exchange and report accuracy for the model, the lexicon and the ensemble in the report.

- [ ] Test `test_lexicon_negation_flips`: "唔會升" < 0, "會升" > 0
- [ ] Test `test_korean_slang_polarity`: "떡상 가즈아" > 0.5, "떡락 손절" < -0.5
- [ ] Test `test_score_bounds_and_conf`: every `sent ∈ [-1,1]`, `sent_conf ∈ [0,1]`
- [ ] Test `test_gold_ensemble_beats_majority_baseline` (accuracy > share of the majority class)
- [ ] Commit

### Task 9 — Bar-level sentiment features

**Files:** `src/senti/features/aggregate.py`, `src/senti/features/technical.py`, tests
**Produces:** `build_features(scored_posts, news, bars) -> DataFrame` keyed by `(ticker, close_utc)`

Features per source and combined:
- `mentions` and `mention_z` (abnormal chatter against the ticker's own 10-day mean)
- `sent_mean`; `sent_ew`, engagement-weighted with `w = log1p(likes + 2·reposts + 0.01·views) · log1p(followers or 1)`
- `bull_ratio`, `disagreement` (std), `sent_ema_6` (decay over 6 bars), `sent_delta`
- `news_sent_decay` (half-life 24h), `news_count`
- **`social_news_gap`** = social − news sentiment (a contrarian signal)
- **`hype_no_move`** = mention_z high while |return| is low

Technicals: `ret_1/3/6`, `rsi_14`, `atr_14`, `vol_z`, `dist_to_support/resistance` (from Task 10), `hour_of_session`.
A bar with no posts gets `mentions=0`, sentiment NaN → 0 and `has_social=0`. The bar is never dropped.

- [ ] Test `test_no_lookahead`: perturbing posts with `ts ≥ close_n` does not change the features at n
- [ ] Test `test_empty_bar_kept_with_flag`
- [ ] Test `test_engagement_weight_monotonic`
- [ ] Commit

### Task 10 — Support / resistance confluence engine (creative piece)

**Files:** `src/senti/features/levels.py`, `tests/test_levels.py`
**Produces:** `compute_levels(bars_1d, bars_60m, posts, price) -> Levels(supports: list[Level], resistances: list[Level])`, where each `Level` has `price` and `strength` ∈ [0,1] and `sources: list[str]`

Five independent level generators, clustered within 0.5·ATR, then scored by confluence:
1. **Floor pivots** (P, S1/S2, R1/R2) from the previous session
2. **Swing fractals** (5-bar highs/lows over 60 days), weighted by touches and recency
3. **Volume profile** high-volume nodes (60m bars, 60 days)
4. **Round-number magnets** (psychological levels for each tick-size regime)
5. **Crowd levels.** Price numbers mentioned in posts ("target 420", "400 撐", "7만원 지지"), parsed with a regex and within ±15% of spot, weighted by engagement. These show where retail is anchored.

Output: the 2 nearest supports below and the 2 nearest resistances above, each with a strength value and its contributing sources.

- [ ] Test `test_pivots_known_values` (hand-computed H/L/C example)
- [ ] Test `test_crowd_level_parsing`: "7만원 지지" → 70000; "420蚊" → 420; "Q3 2026" → ignored
- [ ] Test `test_supports_below_resistances_above_price`
- [ ] Commit

### Task 11 — Model training + rigorous out-of-sample validation

**Files:** `src/senti/model/{dataset,cv,train,evaluate}.py`, tests
**Produces:** `walk_forward_splits(times, min_train_bars=24, test_bars=1, embargo=1)`, `train_and_validate(features, exchange) -> Results(metrics: dict, oos_predictions: DataFrame)`

- **Target:** `y = ln(C[n+1]/C[n])`. Predicted price `P̂[n+1] = C[n]·exp(ŷ)`.
- **Panel:** pooled across the 5 tickers of each exchange with ticker one-hot; also a pooled model across both exchanges.
- **Baselines:** random walk (ŷ = 0), momentum (ŷ = ret_1), price-only Ridge.
- **Models:** Ridge/ElasticNet and a shallow LightGBM (`max_depth=3`, `num_leaves=7`, strong L2, `min_child_samples=20`), plus logistic regression for direction.
- **Validation:** expanding-window walk-forward with a 1-bar embargo. Hyperparameters are tuned only inside the training folds. The **last trading day is a final hold-out**, touched once.
- **Metrics:** MAE/RMSE on price, MAPE, directional hit rate with a binomial p-value, Spearman IC, and a **Diebold-Mariano test against the random walk**.
- **Ablation:** price-only → +social → +news → all. Shows whether sentiment adds anything.
- **Permutation test:** shuffle the sentiment features 200× and report where the real score falls.
- **Daily n+1** (secondary): a small table from the same pipeline on 1d bars, with a small-sample warning.

- [ ] Test `test_splits_never_overlap_and_respect_embargo`
- [ ] Test `test_holdout_not_seen_in_training`
- [ ] Test `test_random_walk_baseline_mae_matches_manual`
- [ ] Commit

### Task 12 — Predict, position engine, live n+1 check

**Files:** `src/senti/model/predict.py`, `src/senti/signals/position.py`, `src/senti/model/evaluate.py` (live part), tests
**Produces:**
- `predict_next(as_of) -> DataFrame[ticker, as_of_close, pred_price, pred_ret, p_up, target_close_utc]`, appended to `data/processed/live_predictions.csv`
- `check_live() -> DataFrame`: fills `actual_price`, `abs_err` and `dir_hit` for every prediction whose target bar has closed
- `suggest_position(pred_ret, p_up, sent, levels, atr, cost_bps=20) -> Position(side, size_pct, entry, stop, target, rr, rationale)`

Rules:
- **Long** when `pred_ret > cost` and `p_up ≥ 0.55` and social sentiment does not disagree. **Short** is the mirror case. Otherwise **Flat**.
- Stop = nearest opposite level − 0.25·ATR. Target = nearest level in the trade direction.
- Size ∝ confidence, capped at 10% per name. Skip the trade if R:R < 1.5.
- If `positions.csv` exists, also show the user's real position, its P&L and whether the signal agrees with it.

- [ ] Test `test_flat_when_edge_below_cost`
- [ ] Test `test_stop_and_target_on_correct_sides`
- [ ] Test `test_check_live_only_scores_closed_bars`
- [ ] Commit

### Task 13 — Visual report

**Files:** `src/senti/report/build.py`, `src/senti/report/templates/report.html.j2`, `tests/test_report.py`
**Produces:** `build_report(as_of) -> Path`, a self-contained HTML file with plotly figures embedded.

Sections per exchange (tabs HK | KR):
1. **Leaderboard table** sorted by mentions, then sentiment: ticker, name, price, Δ%, mentions (sparkline), sentiment score, direction ▲▼●, prediction n+1, suggested position, S1/R1
2. **Sentiment × buzz bubble map**: x = sentiment, y = mention z-score, size = engagement, colour = direction
3. **Sentiment heatmap**: ticker × day, both social and news
4. **Per-ticker card**: price (60m) with S/R bands (thickness = strength), sentiment line overlay, top 3 posts and top 3 headlines, prediction cone
5. **Source mix**: share of mentions by source, plus coverage warnings
6. **Model validation**: ablation table, predicted vs actual (OOS), hit-rate by ticker, DM-test result, permutation histogram
7. **Live n+1 scorecard**: predictions against actual outcomes
8. **Method & limitations** (no follower data on boards, short window, sample size)

- [ ] Test `test_report_renders_with_missing_source` (one source empty → warning banner, no crash)
- [ ] Test `test_leaderboard_sorted_by_mentions_then_sentiment`
- [ ] Commit

### Task 14 — End-to-end run, README, final verification

**Files:** `src/senti/cli.py`, `README.md`
- [ ] `senti run-all --as-of now` on a clean checkout finishes, writes the report, and logs the live n+1 prediction (scored the next morning with `senti check`)
- [ ] `pytest -q` is all green. The live tests are run once manually
- [ ] README: setup, `.env`, commands, architecture diagram, results summary, limitations
- [ ] Attribution scan: search the files and `git log` for co-author trailers, "generated with/by" notes and tool names; the search must return nothing
- [ ] Commit, tag `v1.0`

---

## 6. Review Focus (cases no single happy-path test covers)

1. **Posts at session edges** (lunch break, after close, weekends, `ts == close`) must roll forward to the next bar and never into a bar that has already closed. *Owner: Task 1 tests.*
2. **A ticker with near-zero chatter** in some bars must stay in the dataset with `has_social=0`. The report shows "low coverage", not a fake neutral score. *Owner: Tasks 9 and 13.*
3. **An Apify run that fails, returns nothing or changes schema** for one source: the pipeline continues with the other sources and logs it, and the report shows a banner. *Owner: Tasks 2 and 13.*
4. **Ambiguous or numeric aliases** (700, 小米, 삼성) must not inflate mention counts. *Owner: Task 7.*
5. **Market holidays, halts and missing bars**: n+1 is the next real trading bar, and the live check waits until that bar exists. *Owner: Tasks 6 and 12.*
