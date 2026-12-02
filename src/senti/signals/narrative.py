"""Plain-language read-out per ticker, built deterministically from the snapshot numbers."""
from __future__ import annotations

import math


def _ok(x) -> bool:
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _px(x: float, currency: str) -> str:
    return f"{x:,.0f}" if currency == "KRW" else f"{x:,.2f}"


def ticker_narrative(r: dict, supports: list[dict], resistances: list[dict], window_days: int) -> str:
    """The read-out as one paragraph (for the CSV)."""
    return " ".join(text for _, text in narrative_items(r, supports, resistances, window_days))


def narrative_items(r: dict, supports: list[dict], resistances: list[dict], window_days: int) -> list[tuple[str, str]]:
    """Labelled read-out lines: buzz, mood, positioning, crowd cost, levels, direction, forecast."""
    out: list[tuple[str, str]] = []
    cur = r.get("currency", "")

    # 1. buzz
    per_day = r["mentions"] / max(window_days, 1)
    if r["mentions"] == 0:
        out.append(("Buzz", "No social posts named this stock in the window."))
    else:
        ratio = r["mentions_24h"] / per_day if per_day > 0 else float("nan")
        level = "elevated" if ratio >= 1.5 else "quiet" if ratio <= 0.6 else "normal"
        out.append(("Buzz", f"{level.capitalize()}: {r['mentions_24h']:,} posts in the last 24h against a {per_day:,.0f}/day "
                            f"average over {window_days} days ({ratio:.1f}x)."))

    # 2. mood, change, retail vs news
    s, n = r.get("sent_social"), r.get("sent_news")
    parts = []
    if _ok(s):
        mood = "bullish" if s > 0.05 else "bearish" if s < -0.05 else "mixed"
        txt = f"Retail mood is {mood} ({s:+.2f}"
        if _ok(r.get("bull_ratio")):
            txt += f", {r['bull_ratio']:.0%} of opinionated posts bullish"
        txt += ")"
        if _ok(r.get("sent_delta_24h")) and abs(r["sent_delta_24h"]) >= 0.05:
            txt += f" and {'improving' if r['sent_delta_24h'] > 0 else 'souring'} ({r['sent_delta_24h']:+.2f} vs earlier days)"
        parts.append(txt)
    if _ok(n):
        parts.append(f"news tone is {n:+.2f} across {r['news_count']} headlines")
    if parts:
        sent = "; ".join(parts) + "."
        if _ok(s) and _ok(n) and abs(s - n) >= 0.2 and (s > 0) != (n > 0):
            sent += f" Retail is {'more bullish' if s > n else 'more bearish'} than the headlines, a divergence worth watching."
        out.append(("Mood", sent[0].upper() + sent[1:]))

    # 2b. what verified holders and the crowd say they are doing
    crowd = []
    if _ok(r.get("sent_holders")) and _ok(s):
        crowd.append(f"verified shareholders read {r['sent_holders']:+.2f} against {s:+.2f} for all posters "
                     f"({r['holder_posts']:,} holder posts)")
    if _ok(r.get("sent_insiders")):
        crowd.append(f"employees posting on Blind about their own company read {r['sent_insiders']:+.2f} "
                     f"({r['insider_posts']} insider posts)")
    if _ok(r.get("crowd_net_intent")) and r.get("crowd_intent_posts", 0) >= 5:
        ni = r["crowd_net_intent"]
        crowd.append(f"posts that state a trade lean {'to buying' if ni > 0.1 else 'to selling' if ni < -0.1 else 'neither way'} "
                     f"(net intent {ni:+.2f} over {r['crowd_intent_posts']:,} posts)")
    if _ok(r.get("crowd_trapped_share")) and r["crowd_trapped_share"] >= 0.02:
        crowd.append(f"{r['crowd_trapped_share']:.0%} of posts come from holders stuck in a loss")
    if crowd:
        txt = "; ".join(crowd) + "."
        out.append(("Positioning", txt[0].upper() + txt[1:]))
    if _ok(r.get("crowd_cost_basis")) and r.get("crowd_cost_basis_n", 0) >= 3:
        pnl = r["crowd_pnl_pct"]
        out.append(("Crowd cost", f"Quoted entry prices centre on {_px(r['crowd_cost_basis'], cur)} ({r['crowd_cost_basis_n']} quotes), "
                                  f"so the typical poster is {abs(pnl):.1f}% {'in profit' if pnl >= 0 else 'under water'}: a pain line "
                                  f"where {'break-even selling' if pnl < 0 else 'profit-taking'} can cluster."))

    # 3. price versus levels
    price = r["price"]
    if supports and resistances and _ok(price):
        s1, r1 = supports[0], resistances[0]
        def odds(lv):
            return f", {lv['p_touch_1d']:.0%} odds of a touch by the next close" if _ok(lv.get("p_touch_1d")) else ""
        txt = (f"At {_px(price, cur)} the price sits {(price / s1['price'] - 1) * 100:.1f}% above support "
               f"{_px(s1['price'], cur)} ({', '.join(s1['sources'])}{odds(s1)}) and {(r1['price'] / price - 1) * 100:.1f}% below "
               f"resistance {_px(r1['price'], cur)} ({', '.join(r1['sources'])}{odds(r1)}).")
        crowd = [lv for lv in supports + resistances if "crowd" in lv["sources"]]
        if crowd:
            txt += f" Retail posts anchor on {_px(crowd[0]['price'], cur)}."
        out.append(("Levels", txt))

    if r.get("direction_detail"):
        out.append(("Direction", f"{r['direction']}: {r['direction_detail']}."))

    # 4. forecasts and whether they are tradeable
    f = []
    if _ok(r.get("pred_ret_pct")):
        f.append(f"next hour {r['pred_ret_pct']:+.2f}% (P(up) {r['p_up']:.0%})")
    if _ok(r.get("pred_day_ret_pct")):
        f.append(f"next session close {r['pred_day_ret_pct']:+.2f}%")
    if f:
        status = ("Validated edge: the position engine applies." if r.get("validated_edge")
                  else "No model beat a random walk out of sample, so the forecast is not traded.")
        txt = "; ".join(f) + ". " + status
        out.append(("Forecast", txt[0].upper() + txt[1:]))
    return out
