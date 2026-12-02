"""README results block, generated from metrics.json and the snapshot so it never goes stale.

``update_readme`` replaces the text between the ``<!-- results:start -->`` and
``<!-- results:end -->`` markers of README.md.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

START, END = "<!-- results:start -->", "<!-- results:end -->"
LABEL = {"lihkg": "LIHKG", "telegram": "Telegram", "naver": "Naver", "daum": "Daum", "blind": "Blind", "moomoo": "Moomoo"}


def _n(x, d=1, sign=False) -> str:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return "n/a"
    if not math.isfinite(x):
        return "n/a"
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def _pct(x, d=1) -> str:
    return "n/a" if _n(x) == "n/a" else f"{float(x) * 100:.{d}f}%"


def _px(x, ccy: str) -> str:
    if _n(x) == "n/a":
        return "n/a"
    return f"{float(x):,.0f}" if ccy == "KRW" else f"{float(x):,.2f}"


def results_markdown(processed: Path) -> str:
    m = json.loads((processed / "metrics.json").read_text())
    snap = pd.read_parquet(processed / "snapshot.parquet")
    exs = [e for e in ("HK", "KR") if isinstance(m.get(e), dict)]
    as_of = pd.Timestamp(m["as_of"])
    head = "| | " + " | ".join({"HK": "Hong Kong", "KR": "Korea"}[e] for e in exs) + " |\n|---|" + "---|" * len(exs) + "\n"

    def row(label, f):
        return f"| {label} | " + " | ".join(f(e, m[e]) for e in exs) + " |\n"

    def cov(e, _):
        c = {k: v for k, v in m["coverage"][e].items() if k != "news"}
        return f"{sum(c.values()):,} (" + ", ".join(f"{LABEL.get(k, k)} {v:,}" for k, v in c.items()) + ")"

    def best(e, r):
        b = r["best_learned_model"]
        return f"{b} {_n(r['models'][b]['rmse'])}"

    def hit(e, r):
        b = r["models"][r["best_learned_model"]]
        return f"{_pct(b['hit_rate'])} (p = {_n(b['hit_p'], 2)})"

    def abl(e, r):
        a = {x["features"]: x for x in r.get("ablation", [])}
        return f"{_n(a.get('price', {}).get('rmse'))} → {_n(a.get('all', {}).get('rmse'))}" if a else "n/a"

    def ho(e, r):
        h = r.get("holdout") or {}
        return f"{_pct(h.get('hit_rate'), 0)} over {h.get('n', 0)} predictions" if h else "n/a"

    def daily(e, r):
        d = r.get("daily") or {}
        if not d or not d.get("models"):
            return "n/a"
        return (f"{d['model']} {_n(d['rmse'])} vs random walk {_n(d['models']['random_walk']['rmse'])} "
                f"({d['n']} forecasts, {d['n_days']} days)")

    def vote(e, r):
        v = r.get("vote_backtest") or {}
        return f"{_pct(v.get('hit_rate'), 0)} over {v.get('n_calls', 0)} calls (p = {_n(v.get('p'), 2)})" if v.get("n_calls") else "no calls"

    def sent(e, _):
        s = (m.get("sentiment_check") or {}).get(e) or {}
        sel = s.get("selected", "combiner")
        acc = s.get("acc_combiner_cv") if sel == "combiner" else s.get(f"acc_{sel}")
        return f"{_pct(acc)} ({sel.replace('_', ' ')}; majority class {_pct(s.get('acc_majority'))}; {s.get('n', 0)} labels)"

    out = [f"## Results (10-day window ending {as_of:%d %b %Y %H:%M} UTC)\n\n",
           "_Generated from `data/processed/metrics.json` and the snapshot by `python -m senti readme`._\n\n", head,
           row("Social posts matched to the 5 stocks", cov),
           row("Exa news items", lambda e, _: f"{m['coverage'][e].get('news', 0):,}"),
           row("Sentiment accuracy on labels (scorer used)", sent),
           row("Walk-forward predictions (hourly, n+1)", lambda e, r: f"{r['n_obs']:,}"),
           row("Random walk RMSE (bp)", lambda e, r: _n(r["models"]["random_walk"]["rmse"])),
           row("Best learned model, RMSE (bp)", best),
           row("Best learned model, direction hit rate", hit),
           row("Diebold-Mariano vs random walk (+ = model worse)", lambda e, r: f"stat {_n(r['dm_test']['stat'], 2, True)}, p = {_n(r['dm_test']['p'], 3)}"
        + (" (significantly worse)" if r['dm_test']['p'] < 0.05 and r['dm_test']['stat'] > 0 else "")),
           row("Ablation RMSE: price only → all features", abl),
           row("Permutation test (sentiment shuffled), p", lambda e, r: _n((r.get("permutation") or {}).get("p"), 2)),
           row("Hold-out day, hit rate", ho),
           row("Edge test passed (positions enabled)", lambda e, r: "yes" if r.get("validated_edge") else "no"),
           row("Next-session model RMSE (bp)", daily),
           row("Direction vote replayed on past days", vote),
           "\n**Per-ticker snapshot** (full table in `data/processed/snapshot_<date>.csv` and the report):\n\n",
           "| Exch | Ticker | Price | Mentions | Sentiment | Direction (vote) | n+1 forecast | Position | S1 / R1 |\n",
           "|---|---|---|---|---|---|---|---|---|\n"]
    snap = snap.sort_values(["exchange", "mentions"], ascending=[True, False])
    for r in snap.itertuples():
        sup, res = json.loads(r.supports), json.loads(r.resistances)
        s1 = _px(sup[0]["price"], r.currency) if sup else "n/a"
        r1 = _px(res[0]["price"], r.currency) if res else "n/a"
        out.append(f"| {r.exchange} | {r.symbol} {r.name} | {_px(r.price, r.currency)} | {int(r.mentions):,} | "
                   f"{_n(r.sent_score, 2, True)} | {r.direction} | {_px(r.pred_price, r.currency)} ({_n(r.pred_ret_pct, 2, True)}%) | "
                   f"{r.position_side} | {s1} / {r1} |\n")
    return "".join(out)


def update_readme(readme: Path, processed: Path) -> None:
    text = readme.read_text(encoding="utf-8")
    i, j = text.index(START), text.index(END)
    readme.write_text(text[: i + len(START)] + "\n" + results_markdown(processed) + text[j:], encoding="utf-8")
