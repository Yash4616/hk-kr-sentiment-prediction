# Assignment Brief (verbatim summary)

**HengSeng Sentiment Price Prediction agent — Intern position assessment**
Deadline: within 1 week of receipt.

## Project Overview
Python-based sentiment pipeline that predicts an asset's price at **n+1** from at least **2 sentiment sources**.
Scrape social posts, ingest recent news with **exa.com**, train a predictive model with **rigorous out-of-sample validation**.

## Technical Requirements
- https://apify.com/ — data scraping (alternative data features)
- EXA.com — news sentiment
- Social sources: **2 different sources per exchange** from:
  - Hong Kong: LIHKG, Telegram, Futu/Moomoo Community, AAStocks & ETNet
  - South Korea: Naver Finance 종목토론실, Daum Finance Forums, KakaoTalk Open Chats & Telegram, Blind

## Scope
1. **Sentiment & Price Ingestion (Apify-based)**
   - Social posts about **5 assets per exchange** (ticker, cashtag, keyword searches), **last 10 days**
   - Post timestamp (**UTC aligned**), text, engagement (likes, reposts, views), author follower counts; align to price bars
   - Most recent / relevant news per asset via exa.com
2. **Per ticker:** ticker, asset name, current price · sentiment, direction · position if any · support/resistance levels (creativity expected)
3. **Visual report** per exchange, tickers sorted by social mentions / sentiment score and direction
4. **Predict price at n+1 and check the results**
