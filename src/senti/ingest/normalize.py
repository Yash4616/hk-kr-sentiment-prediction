"""Raw Apify items -> one tidy ``posts`` table (UTC timestamps, common engagement fields).

Columns: post_id, source, exchange, ticker, text, ts_utc, likes, dislikes, replies,
reposts, views, author_id, author_followers, url, context.

``ticker`` is known for Naver/Daum (one board per stock). Telegram and LIHKG posts get
``ticker=None`` here and are matched to tickers later from their text (``context``
carries the LIHKG thread title so replies can inherit the thread's ticker).
"""
from __future__ import annotations

import pandas as pd

from senti.timeutils import to_utc

POST_COLS = [
    "post_id", "source", "exchange", "ticker", "text", "ts_utc", "likes", "dislikes", "replies",
    "reposts", "views", "author_id", "author_followers", "url", "context", "holder_verified",
]


def _num(v):
    try:
        return float(v) if v is not None and v != "" else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=POST_COLS)
    if df.empty:
        df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)
        return df
    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)
    for c in ("likes", "dislikes", "replies", "reposts", "views", "author_followers"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["text"] = df["text"].fillna("").astype(str)
    df["holder_verified"] = df["holder_verified"].astype("boolean")
    return df.dropna(subset=["ts_utc"]).drop_duplicates(["source", "post_id"]).reset_index(drop=True)


def normalize_telegram(items: list[dict]) -> pd.DataFrame:
    rows = [
        {
            "post_id": it["post_id"], "source": "telegram", "exchange": it.get("exchange") or "HK", "ticker": None,
            "text": it.get("text") or "", "ts_utc": to_utc(it["ts"], "UTC"),
            "likes": _num(it.get("reactions")), "dislikes": float("nan"), "replies": float("nan"),
            "reposts": float("nan"), "views": _num(it.get("views")), "author_id": it.get("channel"),
            "author_followers": _num(it.get("subscribers")), "url": it.get("url"),
            "context": it.get("forwarded_from") or "",
        }
        for it in items if it.get("post_id") and it.get("ts")
    ]
    return _frame(rows)


def normalize_lihkg(items: list[dict]) -> pd.DataFrame:
    rows = [
        {
            "post_id": it["post_id"], "source": "lihkg", "exchange": "HK", "ticker": None,
            "text": it.get("text") or "", "ts_utc": to_utc(int(it["ts"]), "UTC"),
            "likes": _num(it.get("likes")), "dislikes": _num(it.get("dislikes")), "replies": _num(it.get("replies")),
            "reposts": float("nan"), "views": float("nan"), "author_id": it.get("author_id"),
            "author_followers": float("nan"), "url": it.get("url"), "context": it.get("title") or "",
        }
        for it in items if it.get("post_id") and it.get("ts")
    ]
    return _frame(rows)


def normalize_naver(items: list[dict]) -> pd.DataFrame:
    rows = []
    for it in items:
        if not it.get("post_id") or not it.get("written_at_kst"):
            continue
        title, body = (it.get("title") or "").strip(), (it.get("body") or "").strip()
        rows.append({
            "post_id": it["post_id"], "source": "naver", "exchange": "KR", "ticker": it["symbol"],
            # mobile list bodies often repeat the title: keep the body then (it is the longer text)
            "text": body if title and body.startswith(title) else f"{title} {body}".strip(),
            "ts_utc": to_utc(it["written_at_kst"], "Asia/Seoul"),
            "likes": _num(it.get("likes")), "dislikes": _num(it.get("dislikes")), "replies": float("nan"),
            "reposts": float("nan"), "views": _num(it.get("views")), "author_id": it.get("author_id"),
            "author_followers": float("nan"), "url": it.get("url"),
            "context": "reply" if (it.get("reply_depth") or 0) else "",
            # Naver marks authors whose shareholding in this stock is verified
            "holder_verified": bool(it.get("holder_verified")),
        })
    return _frame(rows)


def normalize_daum(items: list[dict]) -> pd.DataFrame:
    rows = []
    for it in items:
        if not it.get("post_id") or not it.get("written_at_kst"):
            continue
        title, body = (it.get("title") or "").strip(), (it.get("body") or "").strip()
        rows.append({
            "post_id": it["post_id"], "source": "daum", "exchange": "KR", "ticker": it["symbol"],
            "text": f"{title} {body[:600]}".strip(),
            "ts_utc": to_utc(it["written_at_kst"], "Asia/Seoul"),
            "likes": _num(it.get("likes")), "dislikes": float("nan"), "replies": float("nan"),
            "reposts": float("nan"), "views": _num(it.get("views")), "author_id": it.get("author"),
            "author_followers": float("nan"), "url": it.get("url"), "context": "",
        })
    return _frame(rows)


def normalize_blind(items: list[dict], company_aliases: dict[str, list[str]] | None = None) -> pd.DataFrame:
    """Blind posts; ``context`` = "insider" when the author's employer is the company itself."""
    rows = []
    for it in items:
        if not it.get("post_id") or not it.get("ts"):
            continue
        aff = (it.get("affiliation") or "").strip()
        names = [it.get("company") or ""] + (company_aliases or {}).get(it.get("symbol"), [])
        insider = bool(aff) and any(n and (n in aff or aff in n) for n in names)
        rows.append({
            "post_id": it["post_id"], "source": "blind", "exchange": "KR", "ticker": it["symbol"],
            "text": f"{(it.get('title') or '').strip()} {(it.get('text') or '').strip()}".strip(),
            "ts_utc": to_utc(it["ts"], "UTC"), "likes": _num(it.get("likes")), "dislikes": float("nan"),
            "replies": _num(it.get("comments")), "reposts": float("nan"), "views": float("nan"),
            "author_id": aff or None, "author_followers": float("nan"), "url": it.get("url"),
            "context": "insider" if insider else "", "holder_verified": None,
        })
    return _frame(rows)


def normalize_moomoo(items: list[dict]) -> pd.DataFrame:
    """Moomoo posts and their preview comments. A post's ticker is the stock feed it came from,
    except for posts carried by several stock feeds at once (index / market posts): those get
    ticker=None and are matched from their text like Telegram posts."""
    feeds_of: dict[str, set] = {}
    for it in items:
        if it.get("post_id"):
            feeds_of.setdefault(str(it.get("parent_id") or it["post_id"]), set()).add(it.get("symbol"))
    rows, seen = [], set()
    for it in items:
        pid = str(it.get("post_id") or "")
        if not pid or not it.get("ts") or pid in seen:
            continue
        seen.add(pid)
        root = str(it.get("parent_id") or pid)
        rows.append({
            "post_id": pid, "source": "moomoo", "exchange": "HK",
            "ticker": it.get("symbol") if len(feeds_of.get(root, ())) == 1 else None,
            "text": it.get("text") or "", "ts_utc": to_utc(int(it["ts"]), "UTC"),
            "likes": _num(it.get("likes")), "dislikes": float("nan"), "replies": _num(it.get("comments")),
            "reposts": _num(it.get("shares")), "views": _num(it.get("views")), "author_id": it.get("author_id"),
            "author_followers": float("nan"), "url": it.get("url"),
            "context": "reply" if it.get("kind") == "reply" else "",
        })
    return _frame(rows)


NORMALIZERS = {
    "telegram": normalize_telegram,
    "lihkg": normalize_lihkg,
    "naver": normalize_naver,
    "daum": normalize_daum,
    "blind": normalize_blind,
    "moomoo": normalize_moomoo,
}


def normalize_all(raw: dict[str, list[dict]]) -> pd.DataFrame:
    frames = [NORMALIZERS[src](items) for src, items in raw.items() if src in NORMALIZERS]
    frames = [f for f in frames if not f.empty]
    return pd.concat(frames, ignore_index=True) if frames else _frame([])
