"""Command line: python -m senti <command>."""
from __future__ import annotations

import logging

import pandas as pd
import typer

from senti import pipeline
from senti.config import load_settings

app = typer.Typer(add_completion=False, help="HKEX + KRX retail sentiment pipeline with n+1 price prediction.")


def _setup(verbose: bool):
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "apify_client", "urllib3", "yfinance", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return load_settings()


def _as_of(value: str | None) -> pd.Timestamp:
    if not value or value == "now":
        return pd.Timestamp.now(tz="UTC").floor("min")
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")   # a naive time is read as UTC


@app.command()
def scrape(as_of: str = "now", source: list[str] = typer.Option(None, help="limit to these sources"), verbose: bool = True):
    """Run the Apify scrapers for the 10-day window ending at AS_OF."""
    s = _setup(verbose)
    s.require_keys()
    typer.echo(f"run_id={pipeline.scrape(s, _as_of(as_of), source or None)}")


@app.command()
def backfill(verbose: bool = True):
    """Fill series that hit a page cap (parallel id-range chains on Apify), then re-run `ingest`."""
    s = _setup(verbose)
    s.require_keys()
    typer.echo(pipeline.backfill(s))


@app.command()
def ingest(as_of: str = typer.Option(None, help="defaults to the last scrape time"), no_news: bool = False, verbose: bool = True):
    """Normalise raw posts, fetch Exa news and price bars."""
    s = _setup(verbose)
    pipeline.ingest(s, _as_of(as_of) if as_of else None, fetch_news=not no_news)


@app.command()
def score(no_model: bool = typer.Option(False, help="lexicon only (no model download)"), verbose: bool = True):
    """Clean, match tickers and score sentiment."""
    pipeline.score(_setup(verbose), use_model=not no_model)


@app.command()
def features(verbose: bool = True):
    """Build per-bar sentiment + technical features."""
    pipeline.features(_setup(verbose))


@app.command()
def train(n_perm: int = 100, verbose: bool = True):
    """Walk-forward validation, baselines, ablation, significance tests, final fit."""
    pipeline.model(_setup(verbose), n_perm=n_perm)


@app.command()
def snapshot(verbose: bool = True):
    """Per-ticker snapshot: price, sentiment, direction, position, levels, n+1 forecast."""
    snap = pipeline.snapshot(_setup(verbose))
    cols = ["exchange", "symbol", "name", "price", "mentions", "sent_score", "direction", "pred_price", "position_side"]
    typer.echo(snap.sort_values(["exchange", "mentions"], ascending=[True, False])[cols].to_string(index=False))


@app.command()
def analysis(verbose: bool = True):
    """Lead/lag of sentiment against price and the buzz-spike event study (writes leadlag.json and events.json)."""
    res = pipeline.analysis(_setup(verbose))
    for ex, r in res["leadlag"].items():
        typer.echo(f"{ex} lead/lag: {r['verdict']}")
    for ex, r in res["events"].items():
        typer.echo(f"{ex} events ({r['n_events']}): {r['verdict']}")


@app.command()
def report(verbose: bool = True):
    """Render the self-contained HTML report."""
    typer.echo(f"report: {pipeline.report(_setup(verbose))}")


@app.command()
def check(verbose: bool = True):
    """Score earlier live n+1 forecasts against prices that have since printed."""
    live = pipeline.check(_setup(verbose))
    typer.echo(live.tail(20).to_string(index=False) if len(live) else "no live forecasts yet")


@app.command("run-all")
def run_all(as_of: str = "now", skip_scrape: bool = False, no_model: bool = False, n_perm: int = 100, verbose: bool = True):
    """Every stage end to end."""
    s = _setup(verbose)
    ts = _as_of(as_of)
    if not skip_scrape:
        s.require_keys()
        pipeline.scrape(s, ts)
    # a rebuild reuses the archived posts and the cached news; prices are re-read from Yahoo
    pipeline.ingest(s, None if skip_scrape else ts, fetch_news=not skip_scrape)
    pipeline.score(s, use_model=not no_model)
    pipeline.features(s)
    pipeline.model(s, n_perm=n_perm)
    pipeline.analysis(s)
    pipeline.snapshot(s)
    typer.echo(f"report: {pipeline.report(s)}")


@app.command()
def readme(verbose: bool = False):
    """Regenerate the README results block from metrics.json and the snapshot."""
    _setup(verbose)
    from senti.config import PROCESSED, ROOT
    from senti.report.readme import update_readme

    update_readme(ROOT / "README.md", PROCESSED)
    typer.echo("README results updated")


if __name__ == "__main__":
    app()
