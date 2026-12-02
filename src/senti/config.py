"""Settings loader: config/settings.yaml + secrets from .env."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
REPORTS = ROOT / "reports"
APIFY_DIR = ROOT / "apify"


class ConfigError(RuntimeError):
    pass


@dataclass
class Ticker:
    symbol: str
    yf: str
    name: str
    exchange: str
    aliases: list[str]
    code_aliases: list[str] = field(default_factory=list)
    ambiguous_aliases: list[str] = field(default_factory=list)


@dataclass
class Exchange:
    code: str
    name: str
    tz: str
    currency: str
    sessions: list[tuple[str, str]]
    sources: list[str]
    market_words: list[str]
    tickers: list[Ticker]


@dataclass
class Settings:
    exchanges: dict[str, Exchange]
    window_days: int
    price_lookback_days: int
    raw: dict
    apify_token: str | None
    exa_key: str | None

    def all_tickers(self) -> list[Ticker]:
        return [t for ex in self.exchanges.values() for t in ex.tickers]

    def ticker(self, symbol: str) -> Ticker:
        for t in self.all_tickers():
            if t.symbol == symbol:
                return t
        raise KeyError(symbol)

    def require_keys(self) -> None:
        missing = [k for k, v in (("APIFY_TOKEN", self.apify_token), ("EXA_API_KEY", self.exa_key)) if not v]
        if missing:
            raise ConfigError(f"Missing {', '.join(missing)}: add them to the .env file in the project root (see .env.example).")


def load_settings(path: str | Path | None = None, env_file: str | Path | None = None) -> Settings:
    path = Path(path) if path else ROOT / "config" / "settings.yaml"
    load_dotenv(env_file or ROOT / ".env", override=False)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    exchanges: dict[str, Exchange] = {}
    for code, ex in raw["exchanges"].items():
        tickers = [
            Ticker(
                symbol=str(t["symbol"]),
                yf=str(t["yf"]),
                name=t["name"],
                exchange=code,
                aliases=[str(a) for a in t.get("aliases", [])],
                code_aliases=[str(a) for a in t.get("code_aliases", [])],
                ambiguous_aliases=[str(a) for a in t.get("ambiguous_aliases", [])],
            )
            for t in ex["tickers"]
        ]
        exchanges[code] = Exchange(
            code=code,
            name=ex["name"],
            tz=ex["tz"],
            currency=ex["currency"],
            sessions=[tuple(s) for s in ex["sessions"]],
            sources=list(ex["sources"]),
            market_words=[str(w) for w in ex.get("market_words", [])],
            tickers=tickers,
        )
    return Settings(
        exchanges=exchanges,
        window_days=int(raw.get("window_days", 10)),
        price_lookback_days=int(raw.get("price_lookback_days", 60)),
        raw=raw,
        apify_token=os.getenv("APIFY_TOKEN") or None,
        exa_key=os.getenv("EXA_API_KEY") or None,
    )
