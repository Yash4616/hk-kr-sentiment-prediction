"""Lead/lag and event-study maths on synthetic series (no network, no files)."""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from senti.features import leadlag as ll

START = pd.Timestamp("2026-11-01 00:00", tz="UTC")


def _frame(n: int = 240, n_sym: int = 5, seed: int = 0, sent_leads: int = 0, price_leads: int = 0, ex: str = "HK") -> pd.DataFrame:
    """Per-bar table with the columns the analyses read.

    ``sent_leads=k``: the change in sentiment at bar n moves the return at bar n+k.
    ``price_leads=k``: the return at bar n moves the change in sentiment at bar n+k."""
    rng = np.random.default_rng(seed)
    rows = []
    times = pd.date_range(START, periods=n, freq="h")
    for i in range(n_sym):
        ds = rng.normal(size=n)
        ret = rng.normal(size=n)
        if sent_leads:
            ret[sent_leads:] += 0.9 * ds[:-sent_leads]
        if price_leads:
            ds[price_leads:] += 0.9 * ret[:-price_leads]
        ds1, ds2 = rng.normal(size=n), rng.normal(size=n)
        news = rng.normal(size=n)
        c = 100 * np.exp(np.cumsum(0.002 * ret))
        rows.append(pd.DataFrame({
            "symbol": f"S{i}", "exchange": ex, "close_utc": times, "c": c, "ret_1": 0.002 * ret,
            "sent_decay": np.cumsum(ds), "sent_decay_lihkg": np.cumsum(ds1), "sent_decay_telegram": np.cumsum(ds2), "mentions_lihkg": 3.0, "mentions_telegram": 2.0,
            "news_sent_decay": np.cumsum(news), "mentions": 5.0, "mention_z": 0.0, "sent_bar": 0.1,
        }))
    return pd.concat(rows, ignore_index=True)


# ------------------------------------------------------------------ lead / lag
def test_sentiment_leading_returns_by_two_bars_peaks_at_plus_two():
    res = ll.lead_lag(_frame(sent_leads=2), "HK", ["lihkg", "telegram"], START, n_boot=40)
    lags, social = res["lags"], np.array(res["series"]["social"])
    assert lags[int(np.nanargmax(np.abs(social)))] == 2
    assert social[lags.index(2)] > 0.5
    assert res["lead"]["lag"] == 2
    assert res["verdict"].startswith("Price does not lead retail sentiment")
    assert "sentiment leads price by 2 bars" in res["verdict"]


def test_returns_leading_sentiment_by_one_bar_peaks_at_minus_one():
    res = ll.lead_lag(_frame(price_leads=1), "HK", ["lihkg", "telegram"], START, n_boot=40)
    lags, social = res["lags"], np.array(res["series"]["social"])
    assert lags[int(np.nanargmax(np.abs(social)))] == -1
    assert res["lag"]["lag"] == -1 and res["lag"]["corr"] > 0.5
    assert res["verdict"].startswith("Price leads retail sentiment by 1 bar")
    assert "sentiment does not lead price" in res["verdict"]


def test_other_sources_do_not_pick_up_the_planted_lead():
    res = ll.lead_lag(_frame(sent_leads=2), "HK", ["lihkg", "telegram"], START, n_boot=40)
    s = res["series"]
    assert set(s) == {"social", "lihkg", "telegram", "news"}
    for name in ("lihkg", "telegram", "news"):
        assert np.nanmax(np.abs(s[name])) < 0.25, name


def test_bootstrap_band_is_positive_finite_and_the_noise_band_uses_bar_times():
    f = _frame(n=120)
    res = ll.lead_lag(f, "HK", ["lihkg", "telegram"], START, n_boot=200)
    assert res["n_times"] == 120                      # bar times, not 5 * 120 rows
    assert res["band"] == pytest.approx(ll.sidak_band(120, len(ll.LAGS))) and res["band"] > 1.96 / math.sqrt(120)
    assert math.isfinite(res["bootstrap95"]) and res["bootstrap95"] > 0
    assert res["bootstrap95"] < 0.5                   # pure noise stays small
    assert all(math.isfinite(v) and v > 0 for v in res["bootstrap95_by_series"].values())
    # with the real effect in place the null is unchanged in size but the real peak is far above it
    planted = ll.lead_lag(_frame(n=120, sent_leads=2), "HK", ["lihkg", "telegram"], START, n_boot=200)
    assert planted["lead"]["corr"] > 3 * planted["bootstrap95"]


def test_only_bars_from_the_cutoff_on_are_used():
    f = _frame(n=100)
    res = ll.lead_lag(f, "HK", ["lihkg", "telegram"], START + pd.Timedelta(hours=40), n_boot=20)
    assert res["n_times"] == 60


def test_circular_shift_null_changes_with_seed_but_not_shape():
    f = _frame(n=80)
    xs = [np.diff(g["sent_decay"].to_numpy(), prepend=np.nan) for _, g in f.groupby("symbol")]
    rs = [g["ret_1"].to_numpy() for _, g in f.groupby("symbol")]
    a = ll.circular_shift_null([ll._zscore(x) for x in xs], [ll._zscore(r) for r in rs], n_boot=30, seed=1)
    b = ll.circular_shift_null([ll._zscore(x) for x in xs], [ll._zscore(r) for r in rs], n_boot=30, seed=2)
    assert a.shape == b.shape == (30, len(ll.LAGS))
    assert not np.allclose(a, b)


def test_constant_series_and_empty_exchange_do_not_crash():
    f = _frame(n=60)
    f.loc[f.symbol == "S0", "sent_decay_lihkg"] = 0.0
    res = ll.lead_lag(f, "HK", ["lihkg", "telegram"], START, n_boot=10)
    assert len(res["series"]["lihkg"]) == len(ll.LAGS)
    empty = ll.lead_lag(f, "KR", ["naver", "daum"], START, n_boot=10)
    assert empty["n_times"] == 0 and "Not enough" in empty["verdict"]
    assert set(empty["series"]) == {"social", "news"}      # sources with no in-window posts get no series


def test_verdict_wording():
    lags = ll.LAGS
    corr = [0.0] * len(lags)
    corr[lags.index(-1)] = 0.21
    corr[lags.index(3)] = -0.09
    v = ll.lead_lag_verdict(lags, corr, 0.15)
    assert v == ("Price leads retail sentiment by 1 bar (corr +0.21, above the noise band), so price rises are followed by "
                 "sentiment rises; sentiment does not lead price (strongest corr -0.09 at 3 bars ahead, within the noise band).")
    quiet = ll.lead_lag_verdict(lags, [0.05] * len(lags), 0.15)
    assert "does not lead" in quiet and "above the noise band" not in quiet
    corr[lags.index(0)] = 0.65
    assert ll.lead_lag_verdict(lags, corr, 0.15).endswith("; the two also move together within the same bar (corr +0.65, above the noise band).")


# ------------------------------------------------------------------ events
def _ev_frame(n: int = 60) -> pd.DataFrame:
    return pd.DataFrame({
        "symbol": "A", "exchange": "HK", "close_utc": pd.date_range(START, periods=n, freq="h"),
        "c": 100.0, "mentions": 5.0, "mention_z": 0.0, "sent_bar": 0.2,
    })


def test_event_detection_merges_nearby_spikes_and_keeps_the_first():
    g = _ev_frame()
    g.loc[[5, 10, 12, 15, 17, 30], "mention_z"] = 3.0
    g.loc[40, ["mention_z", "mentions"]] = [3.0, 2.0]       # too few posts
    g.loc[45, "mention_z"] = 1.9                              # not abnormal enough
    cutoff = g["close_utc"].iloc[8]                           # bar 5 is before the window
    # 12 and 15 are within 6 bars of the kept 10; 17 is 7 bars after it, so it starts a new event
    assert ll.detect_events(g, cutoff).tolist() == [10, 17, 30]
    assert ll.detect_events(g, cutoff, merge_bars=1).tolist() == [10, 12, 15, 17, 30]
    assert ll.detect_events(g, cutoff, merge_bars=19).tolist() == [10, 30]   # 30 is 20 bars after 10
    assert ll.detect_events(g, cutoff, merge_bars=20).tolist() == [10]


def test_forward_returns_start_at_the_event_close_with_no_look_ahead():
    c = np.full(30, 100.0)
    c[10:] = 150.0                                            # the jump INTO the event bar (bar 10)
    c[11:] = 150.0 * (1 + 0.01 * np.arange(1, 20))
    fwd = ll.forward_log_returns(c)
    for h in ll.HORIZONS:
        assert fwd[10, h - 1] == pytest.approx(math.log(1 + 0.01 * h))
    assert fwd[10, 0] < 0.02                                  # the +50% jump into bar 10 is not in it
    assert fwd[9, 0] == pytest.approx(math.log(1.5))          # while the bar before it does carry the jump
    assert np.isnan(fwd[29, 0]) and np.isnan(fwd[20, 11])    # nothing after the last close
    assert np.isfinite(fwd[17, 11])


def test_event_study_end_to_end():
    g = _ev_frame(60)
    g["c"] = 100.0 * np.exp(np.cumsum(np.full(60, 0.001)))   # drifts up 10 bp a bar
    g.loc[10, ["mention_z", "mentions", "sent_bar"]] = [4.0, 9.0, 0.5]
    g.loc[30, ["mention_z", "mentions", "sent_bar"]] = [2.5, 4.0, -0.4]
    other = g.assign(symbol="B")
    other.loc[30, ["mention_z", "mentions", "sent_bar"]] = [0.0, 5.0, 0.2]
    other.loc[10, ["mention_z", "mentions", "sent_bar"]] = [3.0, 7.0, 0.3]
    res = ll.event_study(pd.concat([g, other], ignore_index=True), "HK", g["close_utc"].iloc[5], tz="Asia/Hong_Kong", n_boot=200)
    assert res["h"] == list(range(1, 13))
    assert res["bull"]["n"] == 2 and res["bear"]["n"] == 1 and res["n_events"] == 3
    # exact 10 bp a bar drift -> mean cumulative return h * 0.001 for bulls, bears and the baseline
    for side in ("bull", "bear"):
        assert res[side]["mean"] == pytest.approx([0.001 * h for h in res["h"]])
    assert res["baseline"] == pytest.approx([0.001 * h for h in res["h"]])
    assert all(lo - 1e-12 <= m <= hi + 1e-12 for m, lo, hi in zip(res["bull"]["mean"], res["bull"]["lo"], res["bull"]["hi"]))
    ex = res["examples"]
    assert [e["symbol"] for e in ex] == ["A", "B", "A"]       # largest z first
    assert ex[0]["mentions"] == 9 and ex[0]["sent"] == pytest.approx(0.5)
    assert ex[0]["ret_6h_pct"] == pytest.approx(0.6)
    assert ex[0]["time_local"] == (g["close_utc"].iloc[10] + pd.Timedelta(hours=8)).strftime("%a %d %b %H:%M")
    assert "bullish spikes (2)" in res["verdict"]


def test_spikes_on_the_first_bar_of_the_session_are_counted_and_flagged():
    g = _ev_frame(48)                                          # two UTC days of hourly bars
    g.loc[[3, 12], ["mention_z", "mentions"]] = [3.0, 6.0]     # mid-session on day 1
    g.loc[24, ["mention_z", "mentions"]] = [3.5, 6.0]          # 00:00 on day 2 = the day's first bar
    res = ll.event_study(g, "HK", g["close_utc"].iloc[0], tz="UTC", n_boot=20)
    assert res["n_events"] == 3 and res["n_open_bar"] == 1
    assert "first bar of the session" not in res["verdict"]
    g.loc[[3, 12], ["mention_z"]] = 0.0
    res = ll.event_study(g, "HK", g["close_utc"].iloc[0], tz="UTC", n_boot=20)
    assert res["n_open_bar"] == 1 and "The only spike sits on the first bar of the session" in res["verdict"]


def test_events_near_the_end_have_fewer_horizons_and_no_events_is_handled():
    g = _ev_frame(40)
    g.loc[35, ["mention_z", "mentions"]] = [3.0, 5.0]         # only 4 bars after it
    res = ll.event_study(g, "HK", g["close_utc"].iloc[0], n_boot=50)
    assert res["bull"]["n"] == 1
    assert res["bull"]["n_by_h"][:4] == [1, 1, 1, 1] and res["bull"]["n_by_h"][4:] == [0] * 8
    assert math.isnan(res["bull"]["mean"][5])
    none = ll.event_study(_ev_frame(40), "HK", START, n_boot=50)
    assert none["n_events"] == 0 and none["bull"]["n"] == 0 and none["examples"] == []
    assert "nothing to study" in none["verdict"]
    assert len(none["baseline"]) == 12


def test_outputs_serialise_to_strict_json():
    f = _frame(n=60)
    out = {"leadlag": ll.lead_lag(f, "HK", ["lihkg", "telegram"], START, n_boot=10),
           "events": ll.event_study(f, "HK", START, n_boot=10)}
    text = json.dumps(ll.jsonable(out), allow_nan=False)
    back = json.loads(text)
    assert back["leadlag"]["lags"] == ll.LAGS
    assert back["events"]["bull"]["n"] == 0 and back["events"]["bull"]["mean"][0] is None
