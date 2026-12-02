"""Visual report: one self-contained HTML file for the whole pipeline.

``build_report(processed_dir, out_path)`` reads the parquet / json / csv files the
pipeline leaves in ``processed_dir`` and renders a single HTML page (plotly.js, CSS
and every chart inlined, no network access needed to view it).

Everything optional degrades to a visible notice instead of an exception: a missing
live-prediction file, a source with no posts, a metric that is NaN, a ticker with no
price bars.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.offline
from jinja2 import Environment, FileSystemLoader, select_autoescape
from markupsafe import Markup, escape
from plotly.subplots import make_subplots
from plotly.utils import PlotlyJSONEncoder

TEMPLATE_DIR = Path(__file__).with_name("templates")
TITLE = "HK & KR Retail Sentiment Monitor"

# ---------------------------------------------------------------------------------------
# static configuration
# ---------------------------------------------------------------------------------------
EXCHANGES: dict[str, dict[str, Any]] = {
    "HK": dict(
        label="Hong Kong",
        venue="HKEX",
        tz="HKT",
        offset=8,
        sources=["lihkg", "telegram", "moomoo"],
        currency="HKD",
    ),
    "KR": dict(
        label="South Korea",
        venue="KRX",
        tz="KST",
        offset=9,
        sources=["naver", "telegram", "daum", "blind"],
        currency="KRW",
    ),
}
SOURCE_LABEL = {"lihkg": "LIHKG", "telegram": "Telegram", "naver": "Naver", "daum": "Daum", "blind": "Blind", "moomoo": "Moomoo", "news": "News"}
MODEL_ORDER = ["random_walk", "momentum", "ridge_price", "ridge_all", "lgbm_all"]
MODEL_LABEL = {
    "random_walk": "Random walk",
    "momentum": "Momentum",
    "ridge_price": "Ridge, price only",
    "ridge_social": "Ridge, price + social",
    "ridge_news": "Ridge, price + news",
    "ridge_all": "Ridge, all features",
    "lgbm_all": "LightGBM, all features",
}

# chart colours (validated for CVD separation and contrast on both the light and dark surface)
C_BULL = "#0e8f6a"
C_BEAR = "#e0482a"
C_NEUTRAL = "#8a94a1"
C_BLUE = "#257de0"
C_AMBER = "#e39a00"
C_MUTED = "#aeb7c2"
C_INK = "#17202b"
C_INK2 = "#5a6675"
C_GRID = "#e6e9ee"
C_AXIS = "#c3cad3"
C_SURFACE = "#ffffff"
FONT = (
    'system-ui, "Segoe UI", "Helvetica Neue", Arial, "Microsoft JhengHei", "Malgun Gothic", '
    '"Apple SD Gothic Neo", "PingFang HK", "Noto Sans CJK KR", sans-serif'
)
SCORE_SCALE = 0.8  # |score| that fills the half-width of an overview gauge
LOW_MENTIONS = 150

PLOT_CONFIG = {
    "displaylogo": False,
    "responsive": True,
    "displayModeBar": "hover",
    "modeBarButtonsToRemove": ["select2d", "lasso2d", "autoScale2d", "toggleSpikelines"],
    "scrollZoom": False,
}


# ---------------------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------------------
def _f(x: Any, default: float = float("nan")) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def _ok(x: Any) -> bool:
    return math.isfinite(_f(x))


def _minus(s: str) -> str:
    return s.replace("-", "−")


def fmt_int(x: Any) -> str:
    v = _f(x)
    return "—" if not math.isfinite(v) else f"{v:,.0f}"


def fmt_num(x: Any, d: int = 2, sign: bool = False) -> str:
    v = _f(x)
    if not math.isfinite(v):
        return "—"
    return _minus(f"{v:+,.{d}f}" if sign else f"{v:,.{d}f}")


def fmt_pct(x: Any, d: int = 1, sign: bool = False, scale: float = 1.0) -> str:
    v = _f(x)
    if not math.isfinite(v):
        return "—"
    v *= scale
    return _minus(f"{v:+,.{d}f}%" if sign else f"{v:,.{d}f}%")


def fmt_price(x: Any, currency: str = "") -> str:
    v = _f(x)
    if not math.isfinite(v):
        return "—"
    if currency == "KRW" or abs(v) >= 10000:
        return f"{v:,.0f}"
    return f"{v:,.2f}"


def fmt_p(x: Any) -> str:
    v = _f(x)
    if not math.isfinite(v):
        return "—"
    return "<0.001" if v < 0.001 else f"{v:.3f}"


def _glyph(direction: str) -> str:
    return {"Bullish": "▲", "Bearish": "▼"}.get(direction, "●")


def _move_glyph(v: float) -> str:
    if not math.isfinite(v):
        return ""
    return "▲" if v > 0 else ("▼" if v < 0 else "●")


def _cls(direction: str) -> str:
    return {"Bullish": "bull", "Bearish": "bear"}.get(direction, "neu")


def _sign_cls(v: float) -> str:
    return "neu" if not math.isfinite(v) or v == 0 else ("bull" if v > 0 else "bear")


def _tint(score: float) -> int:
    """Chip background strength (percent of the direction colour mixed into the surface)."""
    if not math.isfinite(score):
        return 0
    return int(round(8 + 38 * min(1.0, abs(score) / 0.6)))


def _truncate(text: Any, n: int) -> str:
    s = " ".join(str(text or "").split())
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


def _safe_url(url: Any) -> str:
    u = str(url or "").strip()
    return u if u.lower().startswith(("http://", "https://")) else ""


def _utc(x: Any) -> pd.Timestamp | None:
    try:
        ts = pd.Timestamp(x)
    except (TypeError, ValueError):
        return None
    if ts is pd.NaT or pd.isna(ts):
        return None
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _local(ts: pd.Series | pd.Timestamp, ex: str):
    return ts + pd.Timedelta(hours=EXCHANGES[ex]["offset"])


def _ago(ts: Any, ref: pd.Timestamp | None) -> str:
    t, r = _utc(ts), ref
    if t is None or r is None:
        return ""
    h = (r - t).total_seconds() / 3600
    if h < 0:
        return "today"
    if h < 1:
        return f"{int(h * 60)}m ago"
    if h < 48:
        return f"{int(h)}h ago"
    return f"{int(h // 24)}d ago"


def _levels(raw: Any, price: float) -> list[dict[str, Any]]:
    """Parse a JSON list of {price, strength, sources}; nearest to ``price`` first."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return []
    if not isinstance(raw, list):
        return []
    out = []
    for item in raw:
        if not isinstance(item, dict) or not _ok(item.get("price")):
            continue
        srcs = item.get("sources") or []
        out.append(
            dict(
                price=_f(item["price"]),
                strength=min(1.0, max(0.0, _f(item.get("strength"), 0.5))),
                sources=[str(s) for s in srcs] if isinstance(srcs, list) else [],
                p1=_f(item.get("p_touch_1d")), p5=_f(item.get("p_touch_5d")),
            )
        )
    if math.isfinite(price):
        out.sort(key=lambda d: abs(d["price"] - price))
    return out


# ---------------------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------------------
SNAP_DEFAULTS: dict[str, Any] = dict(
    exchange="", symbol="", name="", currency="", price=np.nan, chg_1d_pct=np.nan, mentions=0, mentions_24h=0,
    mentions_lihkg=np.nan, mentions_telegram=np.nan, mentions_naver=np.nan, mentions_daum=np.nan,
    sent_social=np.nan, sent_news=np.nan, sent_score=np.nan, sent_delta_24h=np.nan, bull_ratio=np.nan,
    direction="Neutral", news_count=0, pred_price=np.nan, pred_ret_pct=np.nan, p_up=np.nan,
    position_side="Flat", position_size_pct=np.nan, entry=np.nan, stop=np.nan, target=np.nan, rr=np.nan,
    rationale="", supports="[]", resistances="[]", coverage="ok", narrative="", pred_day_price=np.nan, pred_day_ret_pct=np.nan,
)


@dataclass
class Data:
    snap: pd.DataFrame
    bars: pd.DataFrame
    feats: pd.DataFrame
    oos: pd.DataFrame
    metrics: dict
    top: dict
    live: pd.DataFrame | None
    notes: list[str] = field(default_factory=list)


def _read_parquet(path: Path, notes: list[str], label: str) -> pd.DataFrame:
    if not path.exists():
        notes.append(f"{label} is missing, so the charts that depend on it are left out.")
        return pd.DataFrame()
    try:
        return pd.read_parquet(path)
    except Exception as exc:  # corrupt or unreadable file
        notes.append(f"{label} could not be read ({type(exc).__name__}).")
        return pd.DataFrame()


def _read_json(path: Path, notes: list[str], label: str) -> dict:
    if not path.exists():
        notes.append(f"{label} is missing.")
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (ValueError, OSError):
        notes.append(f"{label} could not be parsed.")
        return {}


def _load(processed_dir: Path) -> Data:
    notes: list[str] = []
    snap_path = processed_dir / "snapshot.parquet"
    if not snap_path.exists():
        raise FileNotFoundError(f"snapshot.parquet not found in {processed_dir}")
    snap = pd.read_parquet(snap_path)
    for col, default in SNAP_DEFAULTS.items():
        if col not in snap.columns:
            snap[col] = default
    snap["symbol"] = snap["symbol"].astype(str)

    def _times(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
        for c in cols:
            if c in df.columns:
                df[c] = pd.to_datetime(df[c], utc=True, errors="coerce")
        return df

    bars = _times(_read_parquet(processed_dir / "bars_60m.parquet", notes, "bars_60m.parquet"), ["close_utc"])
    feats = _times(_read_parquet(processed_dir / "bar_features.parquet", notes, "bar_features.parquet"), ["close_utc"])
    oos = _times(
        _read_parquet(processed_dir / "oos_predictions.parquet", notes, "oos_predictions.parquet"),
        ["close_utc", "target_close_utc"],
    )
    for df in (bars, feats, oos):
        if "symbol" in df.columns:
            df["symbol"] = df["symbol"].astype(str)
    metrics = _read_json(processed_dir / "metrics.json", notes, "metrics.json")
    top = _read_json(processed_dir / "top_items.json", notes, "top_items.json")

    live = None
    live_path = processed_dir / "live_predictions.csv"
    if live_path.exists():
        try:
            live = pd.read_csv(live_path, dtype={"symbol": str})
            if live.empty:
                live = None
        except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError):
            live = None
    return Data(snap, bars, feats, oos, metrics, top, live, notes)


# ---------------------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------------------
class Figs:
    """Collects plotly figures; the page draws them lazily from one JSON blob."""

    def __init__(self) -> None:
        self.items: dict[str, dict] = {}

    def add(self, key: str, fig: go.Figure, height: int, label: str) -> Markup:
        fig.update_layout(height=height)
        payload = fig.to_plotly_json()
        payload["config"] = PLOT_CONFIG
        self.items[key] = payload
        return Markup(
            f'<div class="plot" id="{escape(key)}" data-fig="{escape(key)}" '
            f'style="height:{int(height)}px" role="img" aria-label="{escape(label)}"></div>'
        )

    def dumps(self) -> str:
        # "<" is escaped so no figure text can close the surrounding <script> element
        return json.dumps(self.items, cls=PlotlyJSONEncoder, separators=(",", ":")).replace("<", "\\u003c")


def _layout(height: int | None = None, **kw: Any) -> dict:
    base = dict(
        template="none",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=12, color=C_INK2),
        margin=dict(l=48, r=16, t=24, b=40),
        hoverlabel=dict(bgcolor=C_SURFACE, bordercolor=C_AXIS, font=dict(family=FONT, size=12, color=C_INK)),
        legend=dict(orientation="h", x=0, y=1.08, xanchor="left", yanchor="bottom", bgcolor="rgba(0,0,0,0)"),
    )
    if height:
        base["height"] = height
    base.update(kw)
    return base


def _axes(fig: go.Figure, **kw: Any) -> None:
    common = dict(
        gridcolor=C_GRID, gridwidth=1, zeroline=False, linecolor=C_AXIS, ticks="outside",
        tickcolor=C_AXIS, ticklen=3, automargin=True,
    )
    common.update(kw)
    fig.update_xaxes(**common)
    fig.update_yaxes(**common)


def _empty_note(text: str) -> Markup:
    return Markup(f'<p class="notice">{escape(text)}</p>')


# ---- bubble: sentiment x buzz ---------------------------------------------------------
def _bubble_fig(rows: list[dict]) -> go.Figure:
    fig = go.Figure(layout=_layout())
    mentions = np.array([r["mentions"] for r in rows], dtype=float)
    m24 = np.array([max(r["mentions_24h"], 0) for r in rows], dtype=float)
    pos = mentions[mentions > 0]
    use_log = bool(pos.size) and float(pos.max() / pos.min()) > 25
    sizeref = 2.0 * max(m24.max(), 1.0) / (46.0**2)
    for direction, colour in (("Bullish", C_BULL), ("Neutral", C_NEUTRAL), ("Bearish", C_BEAR)):
        pts = [r for r in rows if r.get("sent_dir", r["direction"]) == direction and math.isfinite(r["sent_score"])]
        if not pts:
            continue
        fig.add_trace(
            go.Scatter(
                x=[p["sent_score"] for p in pts],
                y=[max(p["mentions"], 1) if use_log else p["mentions"] for p in pts],
                mode="markers+text",
                name=f"{_glyph(direction)} {direction}",
                text=[p["symbol"] for p in pts],
                textposition="top center",
                textfont=dict(size=12),
                meta=dict(role="ring"),
                marker=dict(
                    size=[max(p["mentions_24h"], 0) for p in pts],
                    sizemode="area",
                    sizeref=sizeref,
                    sizemin=9,
                    color=colour,
                    opacity=0.86,
                    line=dict(color=C_SURFACE, width=2),
                ),
                customdata=[[p["name"], p["mentions_24h"], p["p_up_txt"], p["pred_txt"]] for p in pts],
                hovertemplate=(
                    "<b>%{text}</b> %{customdata[0]}<br>"
                    "Sentiment %{x:+.2f}<br>Posts (10 days) %{y:,.0f}<br>Posts (24h) %{customdata[1]:,.0f}<br>"
                    "n+1 %{customdata[3]}, P(up) %{customdata[2]}<extra></extra>"
                ),
            )
        )
    span = max([abs(r["sent_score"]) for r in rows if math.isfinite(r["sent_score"])] + [0.25]) * 1.45
    fig.update_layout(margin=dict(l=62, r=20, t=34, b=52))
    _axes(fig)
    fig.update_xaxes(title_text="Sentiment score, bearish (−1) to bullish (+1)", range=[-span, span], zeroline=False)
    ymax = max(mentions.max() if mentions.size else 1, 1)
    if use_log:
        fig.update_yaxes(title_text="Posts in 10 days (log scale)", type="log", range=[math.log10(max(pos.min() * 0.6, 1)), math.log10(ymax * 2.6)])
    else:
        fig.update_yaxes(title_text="Posts in 10 days", range=[0, ymax * 1.3], rangemode="tozero")
    fig.add_vline(x=0, line=dict(color=C_AXIS, width=1), name="ref")
    fig.add_annotation(xref="paper", yref="paper", x=0.99, y=1.0, xanchor="right", yanchor="top", showarrow=False, text="Loud and bullish", font=dict(size=11, color=C_INK2))
    fig.add_annotation(xref="paper", yref="paper", x=0.01, y=1.0, xanchor="left", yanchor="top", showarrow=False, text="Loud and bearish", font=dict(size=11))
    return fig


# ---- heatmaps: ticker x day -------------------------------------------------------------
def _heat_frames(d: Data, ex: str, symbols: list[str], n_days: int = 10) -> tuple[list[str], pd.DataFrame, pd.DataFrame] | None:
    if d.feats.empty or d.bars.empty or not {"symbol", "close_utc", "sent_ew"} <= set(d.feats.columns):
        return None
    bars = d.bars[d.bars["exchange"] == ex] if "exchange" in d.bars.columns else d.bars
    if bars.empty:
        return None
    days = sorted(_local(bars["close_utc"], ex).dt.normalize().unique())[-n_days:]
    f = d.feats[d.feats["exchange"] == ex].copy() if "exchange" in d.feats.columns else d.feats.copy()
    f["day"] = _local(f["close_utc"], ex).dt.normalize()
    f = f[f["day"].isin(days)]
    w = f["mentions"].astype(float) if "mentions" in f.columns else pd.Series(1.0, index=f.index)
    f["w"] = np.where(f["sent_ew"].notna(), w, 0.0)
    f["ws"] = f["sent_ew"].fillna(0.0) * f["w"]
    g = f.groupby(["symbol", "day"])[["ws", "w"]].sum()
    social = (g["ws"] / g["w"].where(g["w"] > 0)).unstack("day").reindex(index=symbols, columns=days)
    if "news_sent_decay" in f.columns:
        news = f.groupby(["symbol", "day"])["news_sent_decay"].mean().unstack("day").reindex(index=symbols, columns=days)
    else:
        news = pd.DataFrame(np.nan, index=symbols, columns=days)
    labels = [pd.Timestamp(x).strftime("%a %d %b") for x in days]
    social.columns = labels
    news.columns = labels
    return labels, social, news


def _heat_fig(labels: list[str], social: pd.DataFrame, news: pd.DataFrame, names: dict[str, str]) -> go.Figure:
    both = np.concatenate([social.to_numpy(float).ravel(), news.to_numpy(float).ravel()])
    both = both[np.isfinite(both)]
    zmax = min(1.0, math.ceil(max(0.3, float(np.abs(both).max()) if both.size else 0.3) * 10) / 10)
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.03, subplot_titles=("Social posts", "News headlines"))
    syms = [str(x) for x in social.index]
    for col, (frame, label) in enumerate(((social, "Social"), (news, "News")), start=1):
        z = frame.T.to_numpy(float)  # one row per day, one column per ticker
        text = [[_minus(f"{v:+.2f}") if math.isfinite(v) else "" for v in line] for line in z]
        fig.add_trace(
            go.Heatmap(
                z=z.tolist(), x=syms, y=labels, zmin=-zmax, zmax=zmax,
                colorscale=[[0, C_BEAR], [0.5, "#eceff3"], [1, C_BULL]],
                xgap=2, ygap=2, text=text, texttemplate="%{text}", textfont=dict(size=10.5),
                meta=dict(role="heat"), showscale=(col == 2),
                colorbar=dict(
                    orientation="h", thickness=8, len=0.7, x=0.5, xanchor="center", y=-0.13, yanchor="top", outlinewidth=0, ticks="",
                    tickvals=[-zmax, 0, zmax], ticktext=[f"−{zmax:g} bearish", "0", f"+{zmax:g} bullish"],
                ) if col == 2 else None,
                customdata=[[names.get(sym, "") for sym in syms] for _ in labels],
                hovertemplate="%{x} %{customdata}<br>%{y}<br>" + label + " sentiment %{z:+.2f}<extra></extra>",
                hoverongaps=False,
            ),
            row=1, col=col,
        )
    fig.update_layout(**_layout(margin=dict(l=8, r=8, t=34, b=62)))
    fig.update_annotations(font=dict(size=12))
    _axes(fig, showgrid=False)
    fig.update_yaxes(autorange="reversed", ticks="", automargin=True)
    fig.update_xaxes(ticks="", type="category", side="bottom")
    return fig


# ---- per-ticker price card -------------------------------------------------------------
def _price_card_fig(d: Data, ex: str, row: dict, mae: float) -> go.Figure | None:
    sym = row["symbol"]
    if d.bars.empty or "symbol" not in d.bars.columns:
        return None
    b = d.bars[(d.bars["symbol"] == sym) & ((d.bars["exchange"] == ex) if "exchange" in d.bars.columns else True)]
    b = b.dropna(subset=["close_utc", "c"]).sort_values("close_utc")
    if b.empty:
        return None
    loc = _local(b["close_utc"], ex)
    days = sorted(loc.dt.normalize().unique())[-10:]
    keep = loc.dt.normalize().isin(days).to_numpy()
    b, loc = b[keep], loc[keep]
    labels = [t.strftime("%a %d %b %H:%M") for t in loc]
    # a label is a category, so make sure two bars never share one
    labels = [f"{s}" if labels.count(s) == 1 else f"{s} #{i}" for i, s in enumerate(labels)]
    n = len(labels)
    close = b["c"].astype(float).to_numpy()
    last = float(close[-1])
    cats = labels + ["n+1"]

    if not d.feats.empty and {"symbol", "close_utc"} <= set(d.feats.columns):
        f = d.feats[d.feats["symbol"] == sym].set_index("close_utc")
        f = f[~f.index.duplicated(keep="last")].reindex(b["close_utc"])
        sent = f["sent_ew"].to_numpy(float) if "sent_ew" in f.columns else np.full(n, np.nan)
        posts = f["mentions"].fillna(0).to_numpy(float) if "mentions" in f.columns else np.zeros(n)
    else:
        sent, posts = np.full(n, np.nan), np.zeros(n)

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.64, 0.21, 0.15], vertical_spacing=0.035)
    fig.add_trace(
        go.Scatter(
            x=labels, y=close.tolist(), mode="lines", name="Close", line=dict(color=C_BLUE, width=2, shape="linear"),
            hovertemplate="%{y:,.2f}<extra>Close</extra>",
        ),
        row=1, col=1,
    )

    pred = row["pred_price"]
    has_pred = math.isfinite(pred)
    ylo, yhi = float(np.nanmin(close)), float(np.nanmax(close))
    rng = max(yhi - ylo, last * 0.01)

    # support / resistance bands: thickness and opacity follow strength
    placed: list[float] = []
    shown: list[tuple[str, dict]] = []
    for k in range(3):
        for tag, lv in (("S", row["supports"][k] if k < len(row["supports"]) else None), ("R", row["resistances"][k] if k < len(row["resistances"]) else None)):
            if lv and ylo - 0.6 * rng <= lv["price"] <= yhi + 0.6 * rng:
                shown.append((f"{tag}{k + 1}", lv))
    for tag, lv in shown:
        colour = (14, 143, 106) if tag[0] == "S" else (224, 72, 42)
        half = last * (0.0006 + 0.0034 * lv["strength"])
        fig.add_hrect(
            y0=lv["price"] - half, y1=lv["price"] + half, row=1, col=1, layer="below", line_width=0,
            fillcolor=f"rgba({colour[0]},{colour[1]},{colour[2]},{0.10 + 0.26 * lv['strength']:.2f})",
        )
        fig.add_hline(
            y=lv["price"], row=1, col=1, layer="below",
            line=dict(color=f"rgba({colour[0]},{colour[1]},{colour[2]},{0.35 + 0.5 * lv['strength']:.2f})", width=1),
        )
    ymin_all = min([ylo] + [lv["price"] for _, lv in shown] + ([pred - mae] if has_pred and math.isfinite(mae) else []) + ([pred] if has_pred else []))
    ymax_all = max([yhi] + [lv["price"] for _, lv in shown] + ([pred + mae] if has_pred and math.isfinite(mae) else []) + ([pred] if has_pred else []))
    pad = (ymax_all - ymin_all) * 0.07 or last * 0.01
    y_range = [ymin_all - pad, ymax_all + pad]
    span = y_range[1] - y_range[0]
    for tag, lv in shown:  # direct labels, skipped when they would collide
        if all(abs(lv["price"] - p) > 0.05 * span for p in placed):
            placed.append(lv["price"])
            swatch = C_BULL if tag[0] == "S" else C_BEAR
            fig.add_annotation(
                xref="paper", x=1.0, xanchor="left", yref="y", y=lv["price"], showarrow=False,
                text=f"<span style='color:{swatch}'>■</span> {tag} {fmt_price(lv['price'], row['currency'])}",
                font=dict(size=11), xshift=6,
            )

    if has_pred:
        if math.isfinite(mae) and mae > 0:
            fig.add_trace(
                go.Scatter(
                    x=[labels[-1], "n+1", "n+1"], y=[last, pred + mae, pred - mae], mode="lines", fill="toself",
                    line=dict(width=0), fillcolor="rgba(37,125,224,0.16)", hoverinfo="skip", showlegend=False,
                ),
                row=1, col=1,
            )
        fig.add_trace(
            go.Scatter(
                x=[labels[-1], "n+1"], y=[last, pred], mode="lines", line=dict(color=C_INK2, width=1.5, dash="dot"),
                hoverinfo="skip", showlegend=False,
            ),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=["n+1"], y=[pred], mode="markers", name="n+1 forecast", meta=dict(role="ring"),
                marker=dict(symbol="diamond", size=12, color=C_BLUE, line=dict(color=C_SURFACE, width=2)),
                customdata=[[row["pred_txt"], row["p_up_txt"], fmt_price(mae, row["currency"])]],
                hovertemplate="%{y:,.2f}  (%{customdata[0]})<br>P(up) %{customdata[1]}, typical error ±%{customdata[2]}<extra>Forecast, next bar</extra>",
            ),
            row=1, col=1,
        )

    colours = [C_NEUTRAL if not math.isfinite(v) else (C_BULL if v > 0 else C_BEAR) for v in sent]
    fig.add_trace(
        go.Bar(
            x=labels, y=[None if not math.isfinite(v) else float(v) for v in sent], marker_color=colours, name="Sentiment",
            hovertemplate="%{y:+.2f}<extra>Social sentiment</extra>",
        ),
        row=2, col=1,
    )
    fig.add_trace(
        go.Bar(x=labels, y=posts.tolist(), marker_color=C_MUTED, name="Posts", hovertemplate="%{y:,.0f}<extra>Posts</extra>"),
        row=3, col=1,
    )

    day_starts = [i for i in range(n) if i == 0 or loc.iloc[i].normalize() != loc.iloc[i - 1].normalize()]
    fig.update_layout(**_layout(margin=dict(l=58, r=92, t=10, b=40), showlegend=False, hovermode="x unified", bargap=0.2))
    _axes(fig)
    fig.update_xaxes(
        type="category", categoryorder="array", categoryarray=cats, range=[-0.8, n + 1.6],
        tickmode="array", tickvals=[labels[i] for i in day_starts], ticktext=[loc.iloc[i].strftime("%a %d") for i in day_starts],
        showgrid=True, tickangle=0,
    )
    fig.update_yaxes(title_text="Price", range=y_range, row=1, col=1, tickformat=",.0f" if last >= 1000 else ",.2f")
    fig.update_yaxes(title_text="Sentiment", range=[-1, 1], row=2, col=1, tickvals=[-1, 0, 1], zeroline=True, zerolinecolor=C_AXIS)
    fig.update_yaxes(title_text="Posts", row=3, col=1, rangemode="tozero", nticks=3)
    for r in (1, 2):
        fig.update_xaxes(showticklabels=False, row=r, col=1)
    return fig


# ---- overview: n+1 forecast bars ---------------------------------------------------------
def _forecast_fig(boards: dict[str, list[dict]]) -> go.Figure:
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.12, subplot_titles=[f"{EXCHANGES[ex]['label']} ({ex})" for ex in boards])
    allv = [abs(r["pred_ret"]) for rows in boards.values() for r in rows if math.isfinite(r["pred_ret"])]
    lim = max(allv + [0.2]) * 2.5
    for col, (ex, rows) in enumerate(boards.items(), start=1):
        rows = sorted([r for r in rows if math.isfinite(r["pred_ret"])], key=lambda r: r["pred_ret"])
        fig.add_trace(
            go.Bar(
                y=[f"{r['symbol']}  {r['name']}" for r in rows], x=[r["pred_ret"] for r in rows], orientation="h",
                marker_color=[C_BULL if r["pred_ret"] >= 0 else C_BEAR for r in rows],
                text=[f"{_glyph('Bullish' if r['pred_ret'] >= 0 else 'Bearish')} {r['pred_txt']}   {r['p_up_txt']} up" for r in rows],
                textposition="outside", cliponaxis=False, textfont=dict(size=11),
                customdata=[[r["pred_price_txt"], r["price_txt"], r["p_up_txt"]] for r in rows],
                hovertemplate="%{y}<br>Last %{customdata[1]}, forecast %{customdata[0]}<br>Change %{x:+.2f}%, P(up) %{customdata[2]}<extra></extra>",
                showlegend=False,
            ),
            row=1, col=col,
        )
    fig.update_layout(**_layout(margin=dict(l=8, r=8, t=34, b=36), bargap=0.55))
    fig.update_annotations(font=dict(size=13))
    _axes(fig)
    fig.update_xaxes(range=[-lim, lim], title_text="Forecast change to the next bar (%)", zeroline=True, zerolinecolor=C_AXIS, zerolinewidth=1)
    fig.update_yaxes(ticks="", automargin=True)
    return fig


# ---- validation figures ---------------------------------------------------------------------
def _oos_frame(d: Data, ex: str, best: str) -> pd.DataFrame:
    """Best-model out-of-sample rows with last close (bar n), predicted and actual return."""
    if d.oos.empty or not {"exchange", "symbol", "model", "pred_price", "actual_price", "close_utc"} <= set(d.oos.columns):
        return pd.DataFrame()
    o = d.oos[(d.oos["exchange"] == ex) & (d.oos["model"] == best)].copy()
    if o.empty:
        return o
    if not d.bars.empty and "c" in d.bars.columns:
        last = d.bars[["symbol", "close_utc", "c"]].drop_duplicates(["symbol", "close_utc"]).rename(columns={"c": "last_close"})
        o = o.merge(last, on=["symbol", "close_utc"], how="left")
    else:
        o["last_close"] = np.nan
    o["pred_ret"] = (o["pred_price"] / o["last_close"] - 1) * 100
    o["act_ret"] = (o["actual_price"] / o["last_close"] - 1) * 100
    s_p, s_a = np.sign(o["pred_ret"]), np.sign(o["act_ret"])
    o["hit"] = np.where(o["pred_ret"].isna() | o["act_ret"].isna() | (s_p == 0) | (s_a == 0), np.nan, (s_p == s_a).astype(float))
    return o.sort_values("target_close_utc") if "target_close_utc" in o.columns else o


def _scatter_fig(o: pd.DataFrame) -> go.Figure:
    fig = go.Figure(layout=_layout(margin=dict(l=58, r=16, t=34, b=52)))
    ok = o.dropna(subset=["pred_ret", "act_ret"])
    limx = max(float(ok["pred_ret"].abs().max()), 0.02) * 1.1 if len(ok) else 1.0
    limy = max(float(ok["act_ret"].abs().max()), 0.05) * 1.1 if len(ok) else 1.0
    for flag, name, colour, size in ((False, "Walk-forward", C_BLUE, 5), (True, "Hold-out day", C_AMBER, 7)):
        part = ok[ok["is_holdout"].astype(bool) == flag] if "is_holdout" in ok.columns else (ok if not flag else ok.iloc[0:0])
        if part.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=part["pred_ret"].round(4).tolist(), y=part["act_ret"].round(4).tolist(), mode="markers", name=name, meta=dict(role="ring"),
                marker=dict(size=size, color=colour, opacity=0.55 if not flag else 0.95, line=dict(color=C_SURFACE, width=1)),
                customdata=[[sym, t.strftime("%d %b %H:%M"), pp, aa] for sym, t, pp, aa in zip(part["symbol"], _tz_safe(part), part["pred_price"], part["actual_price"])],
                hovertemplate="<b>%{customdata[0]}</b> %{customdata[1]} UTC<br>Predicted %{x:+.3f}%, actual %{y:+.2f}%<br>Price %{customdata[2]:,.2f} vs %{customdata[3]:,.2f}<extra></extra>",
            )
        )
    if len(ok) >= 3 and float(ok["pred_ret"].std()) > 0:
        slope, icpt = np.polyfit(ok["pred_ret"].to_numpy(float), ok["act_ret"].to_numpy(float), 1)
        fig.add_trace(
            go.Scatter(
                x=[-limx, limx], y=[icpt - slope * limx, icpt + slope * limx], mode="lines", name="Linear fit", meta=dict(role="ink"),
                line=dict(color=C_INK2, width=2), hoverinfo="skip",
            )
        )
    _axes(fig)
    fig.update_xaxes(title_text="Predicted change to next bar (%)", range=[-limx, limx], zeroline=True, zerolinecolor=C_AXIS)
    fig.update_yaxes(title_text="Actual change (%)", range=[-limy, limy], zeroline=True, zerolinecolor=C_AXIS)
    return fig


def _tz_safe(df: pd.DataFrame) -> list[pd.Timestamp]:
    col = "target_close_utc" if "target_close_utc" in df.columns else "close_utc"
    return [pd.Timestamp(t) for t in df[col]]


def _series_fig(o: pd.DataFrame, ex: str, symbols: list[str]) -> go.Figure:
    n = len(symbols)
    times = pd.DatetimeIndex(sorted(o["target_close_utc"].dropna().unique()))
    loc = times + pd.Timedelta(hours=EXCHANGES[ex]["offset"])
    labels = [t.strftime("%a %d %b %H:%M") for t in loc]
    lab = dict(zip(times, labels))
    pos = {t: i for i, t in enumerate(times)}
    fig = make_subplots(rows=n, cols=1, shared_xaxes=True, vertical_spacing=0.035)
    first_hold: int | None = None
    for i, sym in enumerate(symbols, start=1):
        part = o[o["symbol"] == sym].sort_values("target_close_utc")
        if part.empty:
            continue
        x = part["target_close_utc"].map(lab).tolist()
        fig.add_trace(go.Scatter(x=x, y=part["actual_price"].tolist(), mode="lines", name="Actual", legendgroup="a", showlegend=(i == 1), line=dict(color=C_INK2, width=1.8), meta=dict(role="ink"), hovertemplate="%{y:,.2f}<extra>Actual</extra>"), row=i, col=1)
        fig.add_trace(go.Scatter(x=x, y=part["pred_price"].tolist(), mode="lines", name="Predicted", legendgroup="p", showlegend=(i == 1), line=dict(color=C_BLUE, width=1.5), hovertemplate="%{y:,.2f}<extra>Predicted</extra>"), row=i, col=1)
        fig.update_yaxes(title_text=sym, row=i, col=1, tickformat=",.0f" if part["actual_price"].iloc[-1] >= 1000 else ",.1f", nticks=4)
        if "is_holdout" in part.columns and part["is_holdout"].astype(bool).any():
            t0 = part.loc[part["is_holdout"].astype(bool), "target_close_utc"].min()
            first_hold = pos[t0] if first_hold is None else min(first_hold, pos[t0])
    if first_hold is not None:
        for i in range(1, n + 1):
            fig.add_vrect(x0=first_hold - 0.5, x1=len(labels) - 0.5, row=i, col=1, fillcolor="rgba(227,154,0,0.16)", line_width=0, layer="below")
        fig.add_annotation(xref="x domain", yref="y domain", x=1, y=1, xanchor="right", yanchor="bottom", showarrow=False, text="Hold-out day", font=dict(size=11))
    day_idx = [i for i in range(len(labels)) if i == 0 or loc[i].normalize() != loc[i - 1].normalize()]
    step = max(1, math.ceil(len(day_idx) / 9))
    day_idx = day_idx[::step]
    fig.update_layout(**_layout(margin=dict(l=70, r=16, t=34, b=36), hovermode="x unified"))
    _axes(fig)
    fig.update_xaxes(
        type="category", categoryorder="array", categoryarray=labels, tickmode="array",
        tickvals=[labels[i] for i in day_idx], ticktext=[loc[i].strftime("%d %b") for i in day_idx], range=[-0.5, len(labels) - 0.5],
    )
    return fig


def _hit_fig(o: pd.DataFrame) -> go.Figure | None:
    ok = o.dropna(subset=["hit"])
    if ok.empty:
        return None
    g = ok.groupby("symbol")["hit"].agg(["mean", "count"]).sort_values("mean", ascending=False)
    ci = 1.96 * np.sqrt(0.25 / g["count"].clip(lower=1))
    fig = go.Figure(layout=_layout(margin=dict(l=8, r=24, t=30, b=44)))
    fig.add_trace(
        go.Scatter(
            x=(g["mean"] * 100).tolist(), y=[f"{s}  (n={int(c)})" for s, c in zip(g.index, g["count"])], mode="markers+text",
            text=[f"{v * 100:.1f}%" for v in g["mean"]], textposition="top center", textfont=dict(size=11), meta=dict(role="ring"),
            error_x=dict(type="data", array=(ci * 100).tolist(), thickness=1.5, width=0, color=C_MUTED),
            customdata=(ci * 100).round(1).tolist(),
            marker=dict(size=11, color=[C_BLUE if m > 0.5 else C_MUTED for m in g["mean"]], line=dict(color=C_SURFACE, width=2)),
            hovertemplate="%{y}<br>Hit rate %{x:.1f}% (95% interval ±%{customdata})<extra></extra>", showlegend=False,
        )
    )
    _axes(fig)
    fig.update_yaxes(range=[len(g) - 0.4, -0.8], ticks="")
    fig.update_xaxes(title_text="Directional hit rate (%), bars show a 95% interval", range=[25, 75])
    fig.add_vline(x=50, line=dict(color=C_INK2, width=1.5), name="ref", annotation_text="coin flip", annotation_position="top", annotation_font_size=11)
    return fig


def _perm_fig(perm: dict) -> go.Figure | None:
    null = [v for v in (perm.get("null") or []) if _ok(v)]
    real = _f(perm.get("real"))
    if not null or not math.isfinite(real):
        return None
    fig = go.Figure(layout=_layout(margin=dict(l=48, r=16, t=30, b=48)))
    fig.add_trace(go.Histogram(x=null, nbinsx=24, marker=dict(color=C_MUTED, line=dict(color=C_SURFACE, width=1)), name="Shuffled sentiment", hovertemplate="%{x}: %{y} runs<extra></extra>", showlegend=False))
    fig.add_vline(x=real, line=dict(color=C_BLUE, width=3), annotation_text=f"real {real:.3f}", annotation_position="top", annotation_font_size=12)
    _axes(fig)
    fig.update_xaxes(title_text=str(perm.get("metric", "metric")).replace("_", " "))
    fig.update_yaxes(title_text=f"Runs (of {len(null)})", rangemode="tozero")
    return fig


def _ablation_fig(abl: list[dict]) -> go.Figure | None:
    rows = [a for a in abl if isinstance(a, dict) and _ok(a.get("mae"))]
    if not rows:
        return None
    labels = [str(a.get("features", "")) for a in rows]
    maes = [_f(a["mae"]) for a in rows]
    hits = [_f(a.get("hit_rate")) * 100 for a in rows]
    best_mae = int(np.argmin(maes))
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.06, subplot_titles=("MAE (bp of return), lower is better", "Hit rate (%), 50 is a coin flip"))
    for col, (vals, fmt) in enumerate(((maes, "{:,.1f}"), (hits, "{:.1f}")), start=1):
        best = best_mae if col == 1 else (int(np.nanargmax(vals)) if np.isfinite(vals).any() else None)
        fig.add_trace(
            go.Scatter(
                x=vals, y=labels, mode="markers+text", text=[fmt.format(v) if math.isfinite(v) else "" for v in vals], textposition="top center", textfont=dict(size=11),
                meta=dict(role="ring"), marker=dict(size=11, color=[C_BLUE if i == best else C_MUTED for i in range(len(vals))], line=dict(color=C_SURFACE, width=2)),
                hovertemplate="%{y}<br>%{x}<extra></extra>", showlegend=False,
            ),
            row=1, col=col,
        )
    fig.add_vline(x=50, row=1, col=2, line=dict(color=C_AXIS, width=1.5), name="ref")
    fig.update_layout(**_layout(margin=dict(l=8, r=24, t=34, b=36)))
    fig.update_annotations(font=dict(size=12))
    _axes(fig)
    fin = [h for h in hits if math.isfinite(h)]
    if fin:
        fig.update_xaxes(range=[min(48.0, min(fin) - 1.5), max(fin) + 1.5], row=1, col=2)
    span = max(maes) - min(maes) or max(maes) * 0.01
    fig.update_xaxes(range=[min(maes) - 0.25 * span, max(maes) + 0.35 * span], row=1, col=1)
    fig.update_yaxes(range=[len(labels) - 0.4, -0.8], ticks="")
    return fig


# ---------------------------------------------------------------------------------------
# context assembly
# ---------------------------------------------------------------------------------------
def _source_counts(snap: pd.DataFrame, ex: str) -> dict[str, int]:
    sub = snap[snap["exchange"] == ex]
    out = {}
    for s in EXCHANGES[ex]["sources"]:
        col = f"mentions_{s}"
        out[s] = int(pd.to_numeric(sub[col], errors="coerce").fillna(0).sum()) if col in sub.columns else 0
    out["news"] = int(pd.to_numeric(sub["news_count"], errors="coerce").fillna(0).sum())
    return out


def _coverage(d: Data) -> dict[str, dict[str, int]]:
    cov = {}
    for ex in EXCHANGES:
        derived = _source_counts(d.snap, ex)
        raw = d.metrics.get("coverage")
        given = raw.get(ex) if isinstance(raw, dict) and isinstance(raw.get(ex), dict) else {}
        cov[ex] = {k: (int(_f(given[k])) if k in given and _ok(given[k]) else v) for k, v in derived.items()}
    return cov


def _board_rows(d: Data, ex: str) -> list[dict]:
    sub = d.snap[d.snap["exchange"] == ex].copy()
    sub["mentions"] = pd.to_numeric(sub["mentions"], errors="coerce").fillna(0)
    sub["sent_score"] = pd.to_numeric(sub["sent_score"], errors="coerce")
    sub = sub.sort_values(["mentions", "sent_score", "symbol"], ascending=[False, False, True], na_position="last", kind="mergesort")
    cur = EXCHANGES[ex]["currency"]
    srcs = EXCHANGES[ex]["sources"]
    top_mentions = max(float(sub["mentions"].max()) if len(sub) else 0.0, 1.0)
    rows: list[dict] = []
    for rank, (_, r) in enumerate(sub.iterrows(), start=1):
        price = _f(r["price"])
        currency = str(r["currency"] or cur)
        direction = str(r["direction"] or "Neutral")
        if direction not in ("Bullish", "Bearish", "Neutral"):
            direction = "Neutral"
        score = _f(r["sent_score"])
        sent_dir = str(r.get("sentiment_label") or "")
        if sent_dir not in ("Bullish", "Bearish", "Neutral"):
            sent_dir = "Bullish" if score > 0.05 else "Bearish" if score < -0.05 else "Neutral"
        mentions = int(_f(r["mentions"], 0))
        parts = {s: max(_f(r.get(f"mentions_{s}"), 0.0), 0.0) for s in srcs}
        total = sum(parts.values())
        mix = [
            dict(key=s, label=SOURCE_LABEL[s], n=int(parts[s]), pct=(parts[s] / total * 100 if total else 0.0))
            for s in srcs
        ]
        chg = _f(r["chg_1d_pct"])
        pred_ret = _f(r["pred_ret_pct"])
        supports, resist = _levels(r["supports"], price), _levels(r["resistances"], price)
        side = str(r["position_side"] or "Flat")
        side = side if side in ("Long", "Short", "Flat") else "Flat"
        low = str(r["coverage"]) == "low"

        def lvl_txt(lv: list[dict]) -> dict | None:
            if not lv:
                return None
            return dict(price=fmt_price(lv[0]["price"], currency), dist=fmt_pct((lv[0]["price"] / price - 1) * 100 if price else float("nan"), 1, sign=True))

        rows.append(
            dict(
                rank=rank, ex=ex, symbol=str(r["symbol"]), name=str(r["name"]), currency=currency, price=price,
                price_txt=fmt_price(price, currency), chg=chg, chg_txt=fmt_pct(chg, 2, sign=True), chg_cls=_sign_cls(chg),
                chg_glyph=_move_glyph(chg),
                mentions=mentions, mentions_txt=fmt_int(mentions), mentions_24h=int(_f(r["mentions_24h"], 0)), m24_txt=fmt_int(r["mentions_24h"]),
                bar_pct=mentions / top_mentions * 100, mix=mix, mix_total=int(total),
                sent_score=score, sent_txt=fmt_num(score, 2, sign=True), sent_cls=_cls(sent_dir), sent_dir=sent_dir, tint=_tint(score),
                sent_social=fmt_num(r["sent_social"], 2, sign=True), sent_news=fmt_num(r["sent_news"], 2, sign=True),
                delta24=fmt_num(r["sent_delta_24h"], 2, sign=True), delta_cls=_sign_cls(_f(r["sent_delta_24h"])),
                gauge=max(-1.0, min(1.0, score / SCORE_SCALE)) * 50 if math.isfinite(score) else 0.0,
                bull_txt=fmt_pct(r["bull_ratio"], 0, scale=100.0),
                direction=direction, dir_cls=_cls(direction), dir_glyph=_glyph(direction),
                pred_price=_f(r["pred_price"]), pred_price_txt=fmt_price(r["pred_price"], currency),
                pred_ret=pred_ret, pred_txt=fmt_pct(pred_ret, 2, sign=True), pred_cls=_sign_cls(pred_ret),
                p_up=_f(r["p_up"]), p_up_txt=fmt_pct(r["p_up"], 0, scale=100.0),
                side=side, side_cls={"Long": "bull", "Short": "bear"}.get(side, "neu"),
                size_txt=fmt_pct(r["position_size_pct"], 1) if side != "Flat" else "",
                entry=fmt_price(r["entry"], currency), stop=fmt_price(r["stop"], currency), target=fmt_price(r["target"], currency),
                rr=fmt_num(r["rr"], 1), rationale=str(r["rationale"] or ""),
                narrative=str(r.get("narrative") or ""), readout=_readout(r.get("narrative_items")),
                pred_day_txt=fmt_pct(_f(r.get("pred_day_ret_pct")), 2, sign=True) if math.isfinite(_f(r.get("pred_day_ret_pct"))) else "",
                pred_day_price_txt=fmt_price(r.get("pred_day_price"), currency) if math.isfinite(_f(r.get("pred_day_price"))) else "",
                supports=supports, resistances=resist, s1=lvl_txt(supports), r1=lvl_txt(resist),
                low=low, news_count=int(_f(r["news_count"], 0)),
                dir_detail=str(r.get("direction_detail") or ""), votes=_votes(r.get("direction_votes")),
                vote_bt=_vote_bt_txt(d.metrics.get(ex)),
                sent_label=str(r.get("sentiment_label") or ""),
                crowd=_crowd_ctx(r, currency),
            )
        )
    return rows


def _model_table(ex: str, ex_metrics: dict) -> dict | None:
    models = ex_metrics.get("models") if isinstance(ex_metrics, dict) else None
    if not isinstance(models, dict) or not models:
        return None
    names = [m for m in MODEL_ORDER if m in models] + sorted(m for m in models if m not in MODEL_ORDER)
    best = ex_metrics.get("best_model")
    rw = (models.get("random_walk") or {}).get("mae")
    rows = []
    for m in names:
        s = models[m] if isinstance(models[m], dict) else {}
        mae = _f(s.get("mae"))
        delta = (mae / _f(rw) - 1) * 100 if math.isfinite(mae) and _ok(rw) and m != "random_walk" else float("nan")
        rows.append(
            dict(
                key=m, label=MODEL_LABEL.get(m, m), best=(m == best), base=(m == "random_walk"),
                mae=fmt_num(mae, 1), rmse=fmt_num(s.get("rmse"), 1), mape=fmt_num(s.get("mape"), 3), hit=fmt_pct(s.get("hit_rate"), 1, scale=100.0),
                hit_p=fmt_p(s.get("hit_p")), ic=fmt_num(s.get("ic"), 3, sign=True), n=fmt_int(s.get("n")),
                delta=fmt_pct(delta, 1, sign=True), delta_cls=("bull" if delta < 0 else "bear") if math.isfinite(delta) else "neu",
            )
        )
    return dict(rows=rows, best=best, best_label=MODEL_LABEL.get(best, best), n_obs=fmt_int(ex_metrics.get("n_obs")))


def _validation_ex(d: Data, ex: str, figs: Figs, symbols: list[str]) -> dict:
    m = d.metrics.get(ex) if isinstance(d.metrics.get(ex), dict) else {}
    out: dict[str, Any] = dict(ex=ex, label=EXCHANGES[ex]["label"], has_metrics=bool(m))
    if not m:
        return out
    out["table"] = _model_table(ex, m)
    best = m.get("best_model")
    models = m.get("models") or {}
    # summary sentence
    b, rw = models.get(best) or {}, models.get("random_walk") or {}
    if out["table"] and _ok(b.get("mae")) and _ok(rw.get("mae")) and best != "random_walk":
        change = (_f(b["mae"]) / _f(rw["mae"]) - 1) * 100
        out["verdict"] = (
            f"For {EXCHANGES[ex]['label']}, {MODEL_LABEL.get(best, best)} is the best model: its MAE is {fmt_pct(abs(change), 1)} "
            f"{'lower' if change < 0 else 'higher'} than a random walk and it calls the direction right "
            f"{fmt_pct(b.get('hit_rate'), 1, scale=100.0)} of the time (p = {fmt_p(b.get('hit_p'))} against a coin flip)."
        )
    elif out["table"] and best == "random_walk":
        bl = m.get("best_learned_model")
        bm = models.get(bl) or {}
        if _ok(bm.get("mae")) and _ok(rw.get("mae")):
            change = (_f(bm["mae"]) / _f(rw["mae"]) - 1) * 100
            out["verdict"] = (
                f"For {EXCHANGES[ex]['label']}, no learned model beat a random walk out of sample. The closest, "
                f"{MODEL_LABEL.get(bl, bl)}, has an MAE {fmt_pct(abs(change), 1)} {'lower' if change < 0 else 'higher'} "
                f"and calls the direction right {fmt_pct(bm.get('hit_rate'), 1, scale=100.0)} of the time "
                f"(p = {fmt_p(bm.get('hit_p'))} against a coin flip)."
            )
        else:
            out["verdict"] = f"For {EXCHANGES[ex]['label']}, no learned model beat a random walk out of sample."
    elif out["table"]:
        out["verdict"] = f"For {EXCHANGES[ex]['label']}, {MODEL_LABEL.get(best, best)} is the best model on this sample; no random-walk comparison is available."
    # ablation
    abl = m.get("ablation") if isinstance(m.get("ablation"), list) else []
    out["ablation_rows"] = [
        dict(features=str(a.get("features", "")), mae=fmt_num(a.get("mae"), 1), rmse=fmt_num(a.get("rmse"), 1), hit=fmt_pct(a.get("hit_rate"), 1, scale=100.0))
        for a in abl if isinstance(a, dict)
    ]
    fig = _ablation_fig(abl)
    out["ablation_fig"] = figs.add(f"fig-abl-{ex}", fig, 230, f"{ex} ablation: MAE and hit rate by feature set") if fig else None
    # DM test
    edge = m.get("edge") if isinstance(m.get("edge"), dict) else None
    if edge and out.get("verdict"):
        failed = [lab for k, lab in (("beats_rw_pre_holdout", "beat the random walk before the hold-out"),
                                     ("dm_significant", "be significantly better on the Diebold-Mariano test"),
                                     ("holdout_not_worse", "hold up on the hold-out day")) if not edge.get(k)]
        out["verdict"] += (" It passes the edge test, so positions are enabled." if edge.get("passed") else
                           f" Positions stay flat: to trade, {MODEL_LABEL.get(edge.get('model'), edge.get('model'))} would have to "
                           + ", ".join(failed) + ".")
    dm = m.get("dm_test") if isinstance(m.get("dm_test"), dict) else None
    if dm and _ok(dm.get("p")):
        sig = _f(dm["p"]) < 0.05
        worse = _f(dm.get("stat")) > 0
        out["dm"] = dict(
            model=MODEL_LABEL.get(dm.get("model"), dm.get("model")), vs=MODEL_LABEL.get(dm.get("vs"), dm.get("vs")),
            stat=fmt_num(dm.get("stat"), 2, sign=True), p=fmt_p(dm.get("p")), sig=sig,
            text=(
                ("The model's squared errors are significantly LARGER than the random walk's at the 5% level: it is worse, not better."
                 if worse else "The model's squared errors are significantly smaller than the random walk's at the 5% level.")
                if sig else
                "The difference is not significant at the 5% level, so on this sample the model cannot be told apart from a random walk."
            ),
        )
    else:
        out["dm"] = None
    # permutation
    perm = m.get("permutation") if isinstance(m.get("permutation"), dict) else None
    pfig = _perm_fig(perm) if perm else None
    out["perm_fig"] = figs.add(f"fig-perm-{ex}", pfig, 250, f"{ex} permutation test histogram") if pfig else None
    out["perm"] = (
        dict(metric=str(perm.get("metric", "")).replace("_", " "), real=fmt_num(perm.get("real"), 3), p=fmt_p(perm.get("p")), n=len(perm.get("null") or []))
        if perm else None
    )
    # holdout / daily
    ho = m.get("holdout") if isinstance(m.get("holdout"), dict) else None
    out["holdout"] = (
        dict(model=MODEL_LABEL.get(ho.get("model"), ho.get("model")), mae=fmt_num(ho.get("mae"), 3), rmse=fmt_num(ho.get("rmse"), 3), hit=fmt_pct(ho.get("hit_rate"), 1, scale=100.0), n=fmt_int(ho.get("n")))
        if ho else None
    )
    dy = m.get("daily") if isinstance(m.get("daily"), dict) else None
    out["daily"] = (
        dict(mae=fmt_num(dy.get("mae"), 3), rmse=fmt_num(dy.get("rmse"), 3), hit=fmt_pct(dy.get("hit_rate"), 1, scale=100.0), n=fmt_int(dy.get("n")),
             n_days=fmt_int(dy.get("n_days"))) if dy else None
    )
    # out-of-sample figures
    o = _oos_frame(d, ex, str(m.get("best_learned_model") or best))
    out["has_oos"] = not o.empty
    if not o.empty:
        ok = o.dropna(subset=["pred_ret", "act_ret"])
        ml = m.get("best_learned_model") or best
        out["oos_stats"] = f"{MODEL_LABEL.get(ml, ml)}: {fmt_int(len(o))} walk-forward predictions, {fmt_int(int(o['is_holdout'].astype(bool).sum()) if 'is_holdout' in o.columns else 0)} of them on the hold-out day."
        if len(ok) >= 3:
            sc = _scatter_fig(o)
            out["scatter"] = figs.add(f"fig-scatter-{ex}", sc, 360, f"{ex} predicted versus actual next-bar change")
        ser_syms = [s for s in symbols if s in set(o["symbol"])]
        if ser_syms:
            out["series"] = figs.add(f"fig-series-{ex}", _series_fig(o, ex, ser_syms), 150 * len(ser_syms) + 70, f"{ex} predicted and actual price over time")
        hf = _hit_fig(o)
        out["hit"] = figs.add(f"fig-hit-{ex}", hf, 80 + 46 * max(len(ser_syms), 1), f"{ex} hit rate by ticker") if hf else None
    return out


def _live_context(d: Data) -> dict:
    live = d.live
    if live is None or live.empty:
        return dict(has=False)
    df = live.copy()
    if "symbol" not in df.columns:
        return dict(has=False)
    for c in ("last_price", "pred_price", "pred_ret_pct", "p_up", "actual_price", "abs_err", "dir_hit"):
        df[c] = pd.to_numeric(df[c], errors="coerce") if c in df.columns else np.nan
    df["symbol"] = df["symbol"].astype(str)
    df["target"] = pd.to_datetime(df["target_close_utc"], utc=True, errors="coerce") if "target_close_utc" in df.columns else pd.NaT
    df = df.sort_values("target", ascending=False)
    scored = df[df["actual_price"].notna()]
    rows = []
    for _, r in df.head(60).iterrows():
        cur = EXCHANGES.get(str(r.get("exchange")), {}).get("currency", "")
        pending = not math.isfinite(r["actual_price"])
        hit = r["dir_hit"]
        rows.append(
            dict(
                ex=str(r.get("exchange", "")), symbol=r["symbol"],
                target=r["target"].strftime("%d %b %H:%M") if pd.notna(r["target"]) else "—",
                last=fmt_price(r["last_price"], cur), pred=fmt_price(r["pred_price"], cur), ret=fmt_pct(r["pred_ret_pct"], 2, sign=True),
                actual="pending" if pending else fmt_price(r["actual_price"], cur),
                err=fmt_price(r["abs_err"], cur) if not pending else "—",
                hit=("pending" if pending or not math.isfinite(hit) else ("hit" if hit >= 0.5 else "miss")),
            )
        )
    hits = scored["dir_hit"].dropna()
    pct_err = (scored["abs_err"] / scored["actual_price"]).dropna() * 100
    return dict(
        has=True, rows=rows, n=len(df), n_scored=len(scored), n_pending=len(df) - len(scored), shown=len(rows),
        hit_rate=fmt_pct(hits.mean() * 100, 1) if len(hits) else "—", mape=fmt_pct(pct_err.mean(), 3) if len(pct_err) else "—",
    )


def _sentiment_check(d: Data) -> list[dict]:
    out = []
    sc = d.metrics.get("sentiment_check") if isinstance(d.metrics.get("sentiment_check"), dict) else {}
    for ex in EXCHANGES:
        s = sc.get(ex) if isinstance(sc.get(ex), dict) else None
        if not s:
            out.append(dict(ex=ex, label=EXCHANGES[ex]["label"], has=False))
            continue
        keys = (("acc_majority", "Majority class (baseline)"), ("acc_lexicon", "Slang lexicon"),
                ("acc_model_multilingual", "Multilingual model"), ("acc_weak_supervision", "Weak-supervision classifier"),
                ("acc_combiner_cv", "Combiner (cross-validated)"))
        if not any(k in s for k, _ in keys):     # older report format
            keys = (("acc_lexicon", "Lexicon"), ("acc_model", "Transformer model"), ("acc_ensemble", "Ensemble"))
        vals = {k: _f(s.get(k)) for k, _ in keys}
        sel = str(s.get("selected") or "")
        sel_lab = {"combiner": "the combiner", "weak_supervision": "the weak-supervision classifier", "lexicon": "the slang lexicon",
                   "model_multilingual": "the multilingual model"}.get(sel, "")
        wacc = s.get("acc_weighted") if isinstance(s.get("acc_weighted"), dict) else {}
        share = _f(s.get("labelled_source_share"))
        note = []
        if sel_lab:
            note.append(f"Scorer used: {sel_lab}, the most accurate on these labels.")
        if sel in wacc:
            note.append(f"Re-weighted to the scored mix of sources it is {fmt_pct(wacc[sel], 1, scale=100.0)}"
                        + (f"; the labelled sources cover {fmt_pct(share, 0, scale=100.0)} of the scored posts." if math.isfinite(share) else "."))
        out.append(
            dict(
                ex=ex, label=EXCHANGES[ex]["label"], has=True, n=fmt_int(s.get("n")), note=" ".join(note),
                bars=[
                    dict(label=lab, txt=fmt_pct(vals[k], 1, scale=100.0), pct=(vals[k] * 100 if math.isfinite(vals[k]) else 0.0), best=(math.isfinite(vals[k]) and vals[k] == max(v for v in vals.values() if math.isfinite(v))))
                    for k, lab in keys
                ],
            )
        )
    return out


def _post_ctx(p: dict, ref: pd.Timestamp | None) -> dict:
    sent = _f(p.get("sent"))
    return dict(
        source=SOURCE_LABEL.get(str(p.get("source")), str(p.get("source") or "")), text=_truncate(p.get("text"), 220), ago=_ago(p.get("ts"), ref),
        likes=fmt_int(p.get("likes")) if _ok(p.get("likes")) else "", views=fmt_int(p.get("views")) if _ok(p.get("views")) else "",
        sent=fmt_num(sent, 2, sign=True), sent_cls=_sign_cls(sent if abs(sent) >= 0.1 else 0.0) if math.isfinite(sent) else "neu", url=_safe_url(p.get("url")),
    )


def _news_ctx(n: dict, ref: pd.Timestamp | None) -> dict:
    sent = _f(n.get("sent"))
    return dict(
        title=_truncate(n.get("title"), 140), domain=str(n.get("domain") or ""), ago=_ago(n.get("ts"), ref),
        sent=fmt_num(sent, 2, sign=True), sent_cls=_sign_cls(sent if abs(sent) >= 0.1 else 0.0) if math.isfinite(sent) else "neu", url=_safe_url(n.get("url")),
    )


def _readout(raw) -> list[dict]:
    try:
        items = json.loads(raw) if isinstance(raw, str) else []
    except ValueError:
        return []
    return [dict(k=str(k), v=str(v)) for k, v in items] if isinstance(items, list) else []


def _vote_bt_txt(m) -> str:
    """One sentence on how the vote did when replayed over past days of the window."""
    bt = m.get("vote_backtest") if isinstance(m, dict) and isinstance(m.get("vote_backtest"), dict) else None
    if not bt:
        return ""
    n = int(_f(bt.get("n_calls"), 0))
    if n == 0:
        return "Replayed over the window, the vote made no directional call on past days."
    return (f"Replayed over the window on its social, news and trend signals, the vote's next-session calls were right "
            f"{fmt_pct(bt.get('hit_rate'), 0, scale=100.0)} of the time ({n} calls over {int(_f(bt.get('n_days'), 0))} days, "
            f"p = {fmt_p(bt.get('p'))} against a coin flip).")


def _votes(raw) -> list[dict]:
    try:
        vs = json.loads(raw) if isinstance(raw, str) else []
    except ValueError:
        return []
    out = []
    for v in vs if isinstance(vs, list) else []:
        vote = int(v.get("vote", 0))
        counted = bool(v.get("counted", True))
        out.append(dict(signal=str(v.get("signal", "")), cls={1: "bull", -1: "bear"}.get(vote, "neu") + ("" if counted else " off"),
                        glyph={1: "▲", -1: "▼"}.get(vote, "●"), counted=counted,
                        title=("" if counted else f"not counted: {v.get('reason', '')}")))
    return out


def _crowd_ctx(r, currency: str) -> list[dict]:
    """Rows for the crowd positioning panel; only the ones with data."""
    rows = []
    ni, n_int = _f(r.get("crowd_net_intent")), int(_f(r.get("crowd_intent_posts"), 0))
    if math.isfinite(ni) and n_int >= 5:
        rows.append(dict(k="Net buy/sell intent", v=fmt_num(ni, 2, sign=True), cls=_sign_cls(ni if abs(ni) >= 0.1 else 0.0),
                         note=f"{n_int:,} posts state a trade"))
    tr = _f(r.get("crowd_trapped_share"))
    if math.isfinite(tr) and tr > 0:
        rows.append(dict(k="Trapped holders", v=fmt_pct(tr * 100, 1), cls="bear" if tr >= 0.03 else "neu", note="posts from holders stuck in a loss"))
    cb, ncb = _f(r.get("crowd_cost_basis")), int(_f(r.get("crowd_cost_basis_n"), 0))
    if math.isfinite(cb) and ncb >= 3:
        pnl = _f(r.get("crowd_pnl_pct"))
        rows.append(dict(k="Crowd cost basis", v=fmt_price(cb, currency), cls="neu", note=f"{ncb} quoted entry prices"))
        if math.isfinite(pnl):
            rows.append(dict(k="Crowd P&L at last price", v=fmt_pct(pnl, 1, sign=True), cls=_sign_cls(pnl), note="pain line distance"))
    si, ni_ = _f(r.get("sent_insiders")), int(_f(r.get("insider_posts"), 0))
    if math.isfinite(si):
        rows.append(dict(k="Employee (insider) mood", v=fmt_num(si, 2, sign=True), cls=_sign_cls(si if abs(si) >= 0.05 else 0.0),
                         note=f"{ni_} Blind posts by the company's own staff"))
    sh, nh = _f(r.get("sent_holders")), int(_f(r.get("holder_posts"), 0))
    if math.isfinite(sh):
        rows.append(dict(k="Verified holders' mood", v=fmt_num(sh, 2, sign=True), cls=_sign_cls(sh if abs(sh) >= 0.05 else 0.0),
                         note=f"{nh:,} posts by verified shareholders"))
    return rows


def _level_ctx(lv: list[dict], tag: str, price: float, currency: str) -> list[dict]:
    return [
        dict(tag=f"{tag}{i}", price=fmt_price(x["price"], currency), dist=fmt_pct((x["price"] / price - 1) * 100 if price else float("nan"), 1, sign=True),
             strength=int(round(x["strength"] * 100)), sources=", ".join(x["sources"]),
             odds=(f"{x['p1'] * 100:.0f}% / {x['p5'] * 100:.0f}%" if math.isfinite(x.get("p1", float("nan"))) else ""))
        for i, x in enumerate(lv[:3], start=1)
    ]


def _exchange_ctx(d: Data, ex: str, rows: list[dict], figs: Figs, cov: dict[str, int], ref: pd.Timestamp | None, best_model: str | None) -> dict:
    cfg = EXCHANGES[ex]
    symbols = [r["symbol"] for r in rows]
    names = {r["symbol"]: r["name"] for r in rows}
    ctx: dict[str, Any] = dict(
        ex=ex, label=cfg["label"], venue=cfg["venue"], tz=cfg["tz"], currency=cfg["currency"], rows=rows, sources=[],
        source_names=" and ".join(SOURCE_LABEL[s] for s in cfg["sources"]),
    )
    total_posts = sum(cov.get(s, 0) for s in cfg["sources"])
    for s in cfg["sources"] + ["news"]:
        n = cov.get(s, 0)
        ctx["sources"].append(dict(key=s, label=SOURCE_LABEL[s], n=fmt_int(n), zero=(n == 0), pct=(n / total_posts * 100 if total_posts and s != "news" else 0.0), is_news=(s == "news")))
    ctx["total_posts"] = fmt_int(total_posts)
    ctx["low"] = [r["symbol"] for r in rows if r["low"]]
    # bubble
    ctx["bubble"] = figs.add(f"fig-bubble-{ex}", _bubble_fig(rows), 400, f"{ex} bubble chart of sentiment against post volume") if rows else None
    # heatmap
    heat = _heat_frames(d, ex, symbols) if symbols else None
    if heat:
        labels, social, news = heat
        ctx["heat"] = figs.add(f"fig-heat-{ex}", _heat_fig(labels, social, news, names), 110 + 29 * len(labels), f"{ex} heatmap of mean sentiment by ticker and day")
    else:
        ctx["heat"] = None
    # per-ticker cards
    top = d.top if isinstance(d.top, dict) else {}
    oos = _oos_frame(d, ex, str(best_model)) if best_model else pd.DataFrame()
    cards = []
    for r in rows:
        mae = float("nan")
        if not oos.empty:
            part = oos[oos["symbol"] == r["symbol"]]
            if len(part):
                mae = float((part["pred_price"] - part["actual_price"]).abs().mean())
        fig = _price_card_fig(d, ex, r, mae)
        items = top.get(r["symbol"]) if isinstance(top.get(r["symbol"]), dict) else {}
        posts = [_post_ctx(p, ref) for p in (items.get("posts") or [])[:3] if isinstance(p, dict)]
        news = [_news_ctx(n, ref) for n in (items.get("news") or [])[:3] if isinstance(n, dict)]
        cards.append(
            dict(
                row=r,
                fig=figs.add(f"fig-card-{ex}-{r['symbol']}", fig, 430, f"{r['symbol']} {r['name']} hourly price with support and resistance, sentiment and posts") if fig else None,
                err=fmt_price(mae, r["currency"]) if math.isfinite(mae) else "",
                supports=_level_ctx(r["supports"], "S", r["price"], r["currency"]),
                resistances=_level_ctx(r["resistances"], "R", r["price"], r["currency"]),
                posts=posts, news=news,
            )
        )
    ctx["cards"] = cards
    return ctx


def _takeaways(boards: dict[str, list[dict]], val: dict[str, dict]) -> list[dict]:
    out = []
    for ex, rows in boards.items():
        if not rows:
            continue
        total = sum(r["mentions"] for r in rows) or 1
        lead = rows[0]
        scored = [r for r in rows if math.isfinite(r["sent_score"])]
        bull = max(scored, key=lambda r: r["sent_score"]) if scored else None
        bear = min(scored, key=lambda r: r["sent_score"]) if scored else None
        up = sum(1 for r in rows if math.isfinite(r["pred_ret"]) and r["pred_ret"] > 0)
        lines = [
            f"{lead['name']} draws the most chatter: {lead['mentions_txt']} posts, {lead['mentions'] / total:.0%} of the five-stock total, and its sentiment reads {lead.get('sent_dir', lead['direction']).lower()} ({lead['sent_txt']})."
        ]
        if bull and bear and bull is not bear:
            lines.append(f"Most bullish: {bull['name']} ({bull['sent_txt']}). Most bearish: {bear['name']} ({bear['sent_txt']}).")
        lines.append(f"The next-bar return forecast is positive for {up} of {len(rows)} tickers; "
                     "it is logged for the live check and only traded when the model passes the edge test.")
        out.append(dict(title=f"{EXCHANGES[ex]['label']}", ex=ex, lines=lines))
    verdicts = [v["verdict"] for v in val.values() if v.get("verdict")]
    if verdicts:
        lines = verdicts[:2] + ["Hourly returns are close to a random walk over a 10-day window; the validation tab shows each model, the ablation and the significance tests."]
    else:
        lines = ["Model metrics are not available for this run."]
    out.append(dict(title="Does it predict?", ex="", lines=lines))
    return out


# ---------------------------------------------------------------------------------------
# "Does chatter lead price?": lead/lag chart, event study and examples
# ---------------------------------------------------------------------------------------
C_ACCENT = "#1757ac"
SRC_COLOR = {  # the same hues as the source chips in the page header
    "lihkg": "#257de0", "telegram": "#f2a600", "naver": "#6a4ce2", "daum": "#ee7fac", "blind": "#1f9d8f", "moomoo": "#2f9e44", "news": "#6f7c8b",
}
_MINUS_RE = re.compile(r"(?<![\w.])-(?=\d)")


def _pretty(text: Any) -> str:
    """Typographic minus for the numbers inside a sentence that was written with an ASCII hyphen."""
    return _MINUS_RE.sub("−", str(text or "").strip())


def _rgba(hex_colour: str, alpha: float) -> str:
    h = hex_colour.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


def _series_label(name: str) -> str:
    return "Social, all sources" if name == "social" else SOURCE_LABEL.get(name, str(name).title())


def _lag_txt(k: int) -> str:
    return "0" if k == 0 else _minus(f"{k:+d}")


def _peak(lags: list[int], vals: list[float], direction: int) -> tuple[int, float] | None:
    """Lag with the largest |corr| among k > 0 (direction +1) or k < 0 (direction -1)."""
    best: tuple[int, float] | None = None
    for k, v in zip(lags, vals):
        if k * direction > 0 and math.isfinite(v) and (best is None or abs(v) > abs(best[1])):
            best = (k, v)
    return best


def _leadlag_series(r: dict) -> tuple[list[int], list[tuple[str, list[float]]]]:
    lags = [int(_f(k, 0)) for k in (r.get("lags") or [])]
    raw = r.get("series") if isinstance(r.get("series"), dict) else {}
    out = []
    for name, vals in raw.items():
        if isinstance(vals, list) and len(vals) == len(lags):
            v = [_f(x) for x in vals]
            if any(math.isfinite(x) for x in v):
                out.append((str(name), v))
    return lags, out


def _leadlag_fig(r: dict) -> go.Figure | None:
    lags, series = _leadlag_series(r)
    if not lags or not series:
        return None
    band, boot = _f(r.get("band")), _f(r.get("bootstrap95"))
    social = dict(series).get("social")
    top = max([abs(x) for _, v in series for x in v if math.isfinite(x)] + [band if math.isfinite(band) else 0.0, boot if math.isfinite(boot) else 0.0, 0.2])
    lim = top * 1.45
    fig = go.Figure(layout=_layout(margin=dict(l=62, r=20, t=40, b=58), hovermode="x unified"))
    xr = [min(lags) - 0.5, max(lags) + 0.5]
    if math.isfinite(band):
        fig.add_hrect(y0=-band, y1=band, fillcolor="rgba(138,148,161,0.20)", line_width=0, layer="below")
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name="Noise band (95%)", line=dict(color="rgba(138,148,161,0.45)", width=10), hoverinfo="skip"))
    if math.isfinite(boot):
        for i, sgn in enumerate((1, -1)):
            fig.add_trace(go.Scatter(x=xr, y=[sgn * boot, sgn * boot], mode="lines", name="Shuffled-sentiment limit", showlegend=(i == 0), line=dict(color=C_INK2, width=1.2, dash="dot"), hoverinfo="skip"))
    dashes = iter(["solid", "dash"])
    for name, vals in series:
        is_social, is_news = name == "social", name == "news"
        fig.add_trace(go.Scatter(
            x=lags, y=[v if math.isfinite(v) else None for v in vals], mode="lines", name=_series_label(name),
            meta=dict(role="ink") if is_social else None,
            line=dict(color=C_INK if is_social else SRC_COLOR.get(name, C_BLUE), width=3.2 if is_social else 2,
                      dash="solid" if is_social else ("dot" if is_news else next(dashes, "dashdot"))),
            hovertemplate="%{y:+.2f}<extra>" + _series_label(name) + "</extra>",
        ))
    if social:  # mark the strongest points of the combined series: the best lag each way and the same bar
        thr = max(band if math.isfinite(band) else 0.0, boot if math.isfinite(boot) else 0.0)
        marks = [p for p in (_peak(lags, social, -1), _peak(lags, social, 1)) if p]
        if 0 in lags and math.isfinite(social[lags.index(0)]) and abs(social[lags.index(0)]) > thr:
            marks.append((0, social[lags.index(0)]))
        if marks:
            fig.add_trace(go.Scatter(
                x=[k for k, _ in marks], y=[v for _, v in marks], mode="markers+text", name="Strongest points", showlegend=False, meta=dict(role="ring"),
                text=[_minus(f"{v:+.2f}") for _, v in marks], textposition=["top center" if v >= 0 else "bottom center" for _, v in marks], textfont=dict(size=11),
                marker=dict(symbol="diamond", size=11, color=C_ACCENT, line=dict(color=C_SURFACE, width=2)), hoverinfo="skip",
            ))
    _axes(fig)
    fig.update_xaxes(
        title_text="Lag k in hourly bars", range=xr, tickmode="array", tickvals=lags, ticktext=[_lag_txt(k) for k in lags], showgrid=False,
    )
    fig.update_yaxes(title_text="Correlation of sentiment change with return", range=[-lim, lim], zeroline=True, zerolinecolor=C_AXIS, tickformat="+.1f")
    fig.add_vline(x=0, line=dict(color=C_AXIS, width=1.5), name="ref")
    fig.add_annotation(xref="x", x=0.25, yref="paper", y=1.0, xanchor="left", yanchor="top", showarrow=False, text="sentiment leads →", font=dict(size=12))
    fig.add_annotation(xref="x", x=-0.25, yref="paper", y=1.0, xanchor="right", yanchor="top", showarrow=False, text="← price leads", font=dict(size=12))
    return fig


def _leadlag_rows(r: dict) -> list[dict]:
    """Table view of the chart: the strongest correlation each way and in the same bar, per series."""
    lags, series = _leadlag_series(r)
    band = _f(r.get("band"), 0.0)
    nulls = r.get("bootstrap95_by_series") if isinstance(r.get("bootstrap95_by_series"), dict) else {}
    rows = []
    for name, vals in series:
        thr = max(band, _f(nulls.get(name), _f(r.get("bootstrap95"), 0.0)))

        def cell(p: tuple[int, float] | None) -> dict | None:
            if not p:
                return None
            return dict(txt=f"k {_lag_txt(p[0])}: {fmt_num(p[1], 2, sign=True)}", sig=abs(p[1]) > thr)

        same = (0, vals[lags.index(0)]) if 0 in lags and math.isfinite(vals[lags.index(0)]) else None
        rows.append(dict(
            label=_series_label(name), color="var(--ink)" if name == "social" else SRC_COLOR.get(name, C_BLUE),
            behind=cell(_peak(lags, vals, -1)), same=cell(same), ahead=cell(_peak(lags, vals, 1)),
        ))
    return rows


def _events_fig(r: dict) -> go.Figure | None:
    h = [int(_f(x, 0)) for x in (r.get("h") or [])]
    if not h:
        return None
    fig = go.Figure(layout=_layout(margin=dict(l=62, r=20, t=40, b=58), hovermode="x unified"))
    drawn = 0
    for key, colour, glyph, word in (("bull", C_BULL, "▲", "Bullish"), ("bear", C_BEAR, "▼", "Bearish")):
        s = r.get(key) if isinstance(r.get(key), dict) else {}
        n = int(_f(s.get("n"), 0))
        mean, lo, hi = ([_f(x) * 100 for x in (s.get(k) or [])] for k in ("mean", "lo", "hi"))
        n_h = s.get("n_by_h")
        if isinstance(n_h, list) and len(n_h) == len(h) == len(mean):  # no line where fewer than 2 spikes still have a price path
            nan = float("nan")
            few = [_f(x, 0.0) < 2 for x in n_h]
            mean = [nan if f else v for v, f in zip(mean, few)]
            lo = [nan if f else v for v, f in zip(lo, few)] if len(lo) == len(h) else lo
            hi = [nan if f else v for v, f in zip(hi, few)] if len(hi) == len(h) else hi
        if n == 0 or len(mean) != len(h) or not any(math.isfinite(m) for m in mean):
            continue
        drawn += 1
        if len(lo) == len(h) and len(hi) == len(h) and any(math.isfinite(x) for x in lo):
            fig.add_trace(go.Scatter(x=h, y=[None if not math.isfinite(v) else v for v in hi], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(
                x=h, y=[None if not math.isfinite(v) else v for v in lo], mode="lines", line=dict(width=0), fill="tonexty",
                fillcolor=_rgba(colour, 0.16), showlegend=False, hoverinfo="skip",
            ))
        fig.add_trace(go.Scatter(
            x=h, y=[None if not math.isfinite(v) else v for v in mean], mode="lines+markers", name=f"{glyph} {word} spikes (n={n})",
            line=dict(color=colour, width=2.4), marker=dict(size=7, color=colour, line=dict(color=C_SURFACE, width=1.5)), meta=dict(role="ring"),
            customdata=[[lo[i] if i < len(lo) else float("nan"), hi[i] if i < len(hi) else float("nan")] for i in range(len(h))],
            hovertemplate="%{y:+.2f}%  (95% interval %{customdata[0]:+.2f}% to %{customdata[1]:+.2f}%)<extra>" + f"{word} spikes" + "</extra>",
        ))
    if not drawn:
        return None
    base = [_f(x) * 100 for x in (r.get("baseline") or [])]
    if len(base) == len(h) and any(math.isfinite(x) for x in base):
        fig.add_trace(go.Scatter(
            x=h, y=[None if not math.isfinite(v) else v for v in base], mode="lines", name="Any bar (baseline)", meta=dict(role="ink"),
            line=dict(color=C_INK2, width=2, dash="dash"), hovertemplate="%{y:+.2f}%<extra>Any bar</extra>",
        ))
    _axes(fig)
    fig.update_xaxes(title_text="Bars after the spike bar's close", tickmode="array", tickvals=h, showgrid=False)
    fig.update_yaxes(title_text="Average cumulative return (%)", zeroline=True, zerolinecolor=C_AXIS, ticksuffix="%", tickformat="+.1f")
    return fig


def _example_rows(examples: Any) -> list[dict]:
    rows = []
    for e in (examples if isinstance(examples, list) else [])[:5]:
        if not isinstance(e, dict):
            continue
        sent, ret = _f(e.get("sent")), _f(e.get("ret_6h_pct"))
        rows.append(dict(
            symbol=str(e.get("symbol", "")), time=str(e.get("time_local", "")), mentions=fmt_int(e.get("mentions")),
            sent=fmt_num(sent, 2, sign=True), sent_cls=_cls("Bullish" if sent > 0.05 else "Bearish" if sent < -0.05 else "Neutral"),
            ret=fmt_pct(ret, 2, sign=True), ret_cls=_sign_cls(ret), ret_glyph=_move_glyph(ret),
        ))
    return rows


def _chatter_json(path: Path, what: str) -> tuple[dict, str]:
    """(content, notice). A missing or unreadable file gives an empty dict and a visible notice."""
    if not path.exists():
        return {}, f"{what} ({path.name}) has not been written yet. Run `python -m senti analysis` to create it."
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return {}, f"{what} ({path.name}) could not be read."
    return (data, "") if isinstance(data, dict) else ({}, f"{what} ({path.name}) is not in the expected format.")


def _chatter_context(processed_dir: Path, figs: Figs) -> dict:
    """Everything the template needs for the "Does chatter lead price?" tab; never raises on bad input."""
    ll_data, ll_note = _chatter_json(Path(processed_dir) / "leadlag.json", "The lead/lag result")
    ev_data, ev_note = _chatter_json(Path(processed_dir) / "events.json", "The event study")
    blocks = []
    for ex, cfg in EXCHANGES.items():
        b: dict[str, Any] = dict(ex=ex, label=cfg["label"], ll=None, ev=None, ll_note="", ev_note="")
        r = ll_data.get(ex)
        if isinstance(r, dict):
            try:
                fig = _leadlag_fig(r)
                band, boot = _f(r.get("band")), _f(r.get("bootstrap95"))
                b["ll"] = dict(
                    verdict=_pretty(r.get("verdict")), rows=_leadlag_rows(r), n_times=fmt_int(r.get("n_times")),
                    band=fmt_num(band, 2), boot=fmt_num(boot, 2),
                    fig=figs.add(f"fig-leadlag-{ex}", fig, 400, f"{cfg['label']} cross-correlation of sentiment change and return by lag") if fig else None,
                )
            except Exception as exc:  # malformed content: say so, keep the rest of the page
                b["ll_note"] = f"The lead/lag result for {cfg['label']} could not be drawn ({type(exc).__name__})."
        elif ll_data:
            b["ll_note"] = f"leadlag.json has no result for {cfg['label']}."
        r = ev_data.get(ex)
        if isinstance(r, dict):
            try:
                fig = _events_fig(r)
                bull, bear = (r.get(k) if isinstance(r.get(k), dict) else {} for k in ("bull", "bear"))
                b["ev"] = dict(
                    verdict=_pretty(r.get("verdict")), examples=_example_rows(r.get("examples")),
                    n_bull=int(_f(bull.get("n"), 0)), n_bear=int(_f(bear.get("n"), 0)),
                    fig=figs.add(f"fig-events-{ex}", fig, 400, f"{cfg['label']} average cumulative return after bullish and bearish buzz spikes") if fig else None,
                )
            except Exception as exc:
                b["ev_note"] = f"The event study for {cfg['label']} could not be drawn ({type(exc).__name__})."
        elif ev_data:
            b["ev_note"] = f"events.json has no result for {cfg['label']}."
        blocks.append(b)
    return dict(blocks=blocks, any=any(b["ll"] or b["ev"] for b in blocks), notes=[n for n in (ll_note, ev_note) if n])


# ---------------------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------------------
def build_report(processed_dir: Path, out_path: Path) -> Path:
    """Render the report for ``processed_dir`` to ``out_path`` and return the path."""
    processed_dir, out_path = Path(processed_dir), Path(out_path)
    d = _load(processed_dir)
    figs = Figs()
    raw_cov = d.metrics.get("coverage") if isinstance(d.metrics.get("coverage"), dict) else {}
    for ex in EXCHANGES:
        run_srcs = [s for s in (raw_cov.get(ex) or {}) if s != "news" and s in SOURCE_LABEL]
        if run_srcs:
            EXCHANGES[ex]["sources"] = run_srcs

    as_of = _utc(d.metrics.get("as_of"))
    if as_of is None and not d.bars.empty and "close_utc" in d.bars.columns:
        as_of = d.bars["close_utc"].max()
    cov = _coverage(d)

    # banners: any source with no posts / headlines
    banners: list[dict] = []
    for ex, cfg in EXCHANGES.items():
        empty = [s for s in cfg["sources"] if cov[ex].get(s, 0) == 0]
        alive = [SOURCE_LABEL[s] for s in cfg["sources"] if s not in empty]
        for s in empty:
            tail = f"{cfg['label']} sentiment now rests on {', '.join(alive)}{' and news' if cov[ex].get('news', 0) else ''}." if alive else f"{cfg['label']} has no social coverage in this run."
            banners.append(dict(level="warn", text=f"{SOURCE_LABEL[s]} returned no posts for {cfg['label']} in the 10-day window. {tail}"))
        if cov[ex].get("news", 0) == 0:
            banners.append(dict(level="warn", text=f"No news headlines were found for {cfg['label']}. News sentiment is blank and the combined score uses social posts only."))
    if d.metrics.get("synthetic"):
        banners.append(dict(level="info", text="Demonstration data: every number on this page is synthetic and exists only to show the layout. It is not market data."))
    for note in d.notes:
        banners.append(dict(level="info", text=note))

    boards = {ex: _board_rows(d, ex) for ex in EXCHANGES}
    val = {
        ex: _validation_ex(d, ex, figs, [r["symbol"] for r in boards[ex]])
        for ex in EXCHANGES
    }
    exchanges = {
        ex: _exchange_ctx(d, ex, boards[ex], figs, cov[ex], as_of, ((d.metrics.get(ex) or {}).get("best_learned_model") or (d.metrics.get(ex) or {}).get("best_model")) if isinstance(d.metrics.get(ex), dict) else None)
        for ex in EXCHANGES
    }
    overview_fig = figs.add("fig-forecast", _forecast_fig(boards), 330, "Next-bar forecast change for every ticker") if any(boards.values()) else None
    chatter = _chatter_context(processed_dir, figs)

    if as_of is not None:
        as_of_ctx = dict(
            utc=as_of.strftime("%d %b %Y %H:%M"),
            hk=(as_of + pd.Timedelta(hours=8)).strftime("%H:%M"),
            kr=(as_of + pd.Timedelta(hours=9)).strftime("%H:%M"),
            iso=as_of.isoformat(),
        )
    else:
        as_of_ctx = None

    chips = []
    for ex, cfg in EXCHANGES.items():
        for s in cfg["sources"] + ["news"]:
            chips.append(dict(ex=ex, key=s, label=SOURCE_LABEL[s], n=fmt_int(cov[ex].get(s, 0)), zero=cov[ex].get(s, 0) == 0, unit="headlines" if s == "news" else "posts"))

    ctx = dict(
        title=TITLE,
        as_of=as_of_ctx,
        chips=chips,
        banners=banners,
        boards=boards,
        takeaways=_takeaways(boards, val),
        forecast_fig=overview_fig,
        exchanges=exchanges,
        validation=val,
        live=_live_context(d),
        sent_check=_sentiment_check(d),
        chatter=chatter,
        figs_json=Markup(figs.dumps()),
        plotly_js=Markup(plotly.offline.get_plotlyjs()),
        has_data=any(boards.values()),
    )
    env = Environment(loader=FileSystemLoader(str(TEMPLATE_DIR)), autoescape=select_autoescape(["html", "j2"]), trim_blocks=True, lstrip_blocks=True)
    html = env.get_template("report.html.j2").render(**ctx)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path
