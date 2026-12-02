# Roadmap: one-day build (Wed 2 Dec 2026)

Total about 9.5 hours of build time. The 10-day scrape runs on Apify **in the background** while the NLP and modelling code is written, so the slowest part does not block anything.

| Block | Time | Build | Plan tasks | Done when |
|---|---|---|---|---|
| **1** | 0:00–0:30 | Scaffold, config, `.env`, UTC alignment + tests | 0, 1 | `pytest` green, keys load |
| **2** | 0:30–1:30 | **Source spike** + Apify runner + Telegram adapter | 2 | Each of the 4 sources returns ≥ 10 real posts for 1 ticker, or its fallback is chosen |
| **3** | 1:30–2:30 | LIHKG/AAStocks + Naver + Daum adapters; **start the full 10-day scrape (background)**; Exa news; price bars | 3, 4, 5, 6 | All Apify runs started; news and bars saved |
| **4** | 2:30–4:00 | Cleaning, ticker matching, spam filter, sentiment (lexicon + model) | 7, 8 | Slang tests green; 30 posts per exchange spot-checked |
| **5** | 4:00–5:00 | Bar features + S/R confluence levels | 9, 10 | No-look-ahead test green |
| **6** | 5:00–6:30 | Walk-forward models, baselines, ablation, DM + permutation tests | 11 | `metrics.json` written |
| **7** | 6:30–8:00 | Position engine + visual HTML report | 12, 13 | Report renders both exchanges |
| **8** | 8:00–9:30 | `run-all` from clean, README, n+1 prediction logged, attribution scan | 14 | Submission-ready |
| next morning | 5 min | `senti check`: score the logged n+1 prediction against the actual price | 12 | Live scorecard filled (optional add-on to the submission) |

## How "predict n+1 and check" is covered in one day

1. **Walk-forward out-of-sample** over the 10-day window: every hourly bar is predicted using only the bars before it.
2. **Final hold-out:** the last trading day is never used for training or tuning, and it is scored once.
3. **Live forward prediction:** the next bar after the run is predicted and logged with a timestamp. `senti check` scores it as soon as that bar closes.

## Cut for the one-day build

| Cut | Replaced by |
|---|---|
| Per-language FinBERT models (about 1.5 GB of downloads) | One multilingual sentiment model + Cantonese/Korean slang lexicon; FinBERT for English news only |
| 100-post gold set per exchange | 30-post spot check per exchange, accuracy shown in the report |
| PDF export | HTML only (it can be printed to PDF from the browser) |
| Daily n+1 model | Shown as a small secondary table only |
| Multi-day live scorecard | One live n+1 check (next bar) |

## Risks and fallbacks

| Risk | Fallback (decided in block 2) |
|---|---|
| LIHKG blocked by Cloudflare | AAStocks per-stock comments as the 2nd HK source |
| Daum discussion endpoint unreachable | KR Telegram stock channels as the 2nd KR source |
| Apify credit runs low | Page caps per ticker; titles first, bodies only for top posts; raw cache, nothing scraped twice |
| Too few rows for a stable model | Pooled panel per exchange, strong regularisation, random-walk baseline reported honestly |
| Model download slow | Lexicon-only scoring path (already built and tested) |

## Definition of done (maps to the brief)

- [ ] Apify scraping: 5 tickers × 2 exchanges, 2 sources each, last 10 days
- [ ] UTC timestamps, text, engagement, follower counts (where the source exposes them), aligned to bars
- [ ] Exa news per ticker
- [ ] Per ticker: ticker, name, current price, sentiment, direction, position, S/R levels
- [ ] Visual report per exchange, sorted by mentions / sentiment, with direction
- [ ] n+1 prediction with walk-forward OOS validation, hold-out, and a live forward check
- [ ] No tool or co-author attribution anywhere (files, commits, metadata)
