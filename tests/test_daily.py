import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from senti.model.daily import (FEATURE_SETS_1D, MODELS_1D, SENT_FEATS_1D, build_daily_frame, evaluate_daily,
                               predict_next_day)
from senti.model.train import walk_forward_splits

TZ = "Asia/Hong_Kong"
SYMS = ("AAA", "BBB", "CCC")
SOCIAL = ["mentions", "mention_z", "sent_ew", "sent_ew_3d", "bull_ratio"]
POST_COLS = ["ticker", "exchange", "source", "ts_utc", "sent", "likes", "reposts", "views", "author_followers",
             "is_spam", "is_dup"]


def _bars(symbols=SYMS, n=35, start="2026-10-05", skip=(), seed=0):
    """Weekday daily bars closing 08:00 UTC; ``skip`` is a set of (symbol, day index) with no bar."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, periods=n)
    rows = []
    for s in symbols:
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
        for i, day in enumerate(days):
            if (s, i) in skip:
                continue
            close = (day + pd.Timedelta(hours=8)).tz_localize("UTC")
            rows.append({"symbol": s, "exchange": "HK", "interval": "1d", "open_utc": close - pd.Timedelta(hours=6.5),
                         "close_utc": close, "o": c[i] * 0.999, "h": c[i] * 1.01, "l": c[i] * 0.99, "c": c[i],
                         "v": float(rng.uniform(1e6, 2e6))})
    return pd.DataFrame(rows)


def _closes(bars, sym="AAA"):
    return list(bars[bars["symbol"] == sym].sort_values("close_utc")["close_utc"])


def _posts(rows):
    """rows: (symbol, ts_utc, sent[, is_spam, is_dup]). Timestamps use the same microsecond unit as the real data."""
    recs = []
    for r in rows:
        sym, ts, sent = r[:3]
        spam, dup = (r[3], r[4]) if len(r) > 3 else (False, False)
        recs.append([sym, "HK", "telegram", ts, sent, 5.0, 0.0, 100.0, 0.0, spam, dup])
    df = pd.DataFrame(recs, columns=POST_COLS)
    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True).dt.as_unit("us")
    return df


def _news(rows):
    df = pd.DataFrame(rows, columns=["symbol", "ts_utc", "sent"])
    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)
    return df


NO_NEWS = pd.DataFrame(columns=["symbol", "ts_utc", "sent"])
EXCH = {"HK": SimpleNamespace(sources=["telegram", "lihkg"])}


def _build(bars, posts, news=NO_NEWS, window_start=None):
    ws = window_start if window_start is not None else _closes(bars)[0] - pd.Timedelta(days=1)
    return build_daily_frame(bars, posts, news, EXCH, ws)


def _random_posts(bars, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for s in SYMS:
        for close in _closes(bars, s):
            for _ in range(rng.poisson(4)):
                rows.append((s, close - pd.Timedelta(minutes=int(rng.integers(1, 1400))), float(rng.uniform(-1, 1))))
    return _posts(rows)


def _panel(seed=0, n_window=15, n_bars=35):
    """3 symbols x 15 days inside the window, with 20 earlier days of price history for the technicals."""
    bars = _bars(n=n_bars, seed=seed)
    ws = _closes(bars)[n_bars - n_window] - pd.Timedelta(hours=1)
    news = _news([(s, c - pd.Timedelta(hours=5), float(np.sin(i))) for s in SYMS for i, c in enumerate(_closes(bars, s))])
    return _build(bars, _random_posts(bars, seed + 1), news, ws), bars


def test_post_after_close_does_not_change_that_day_and_lands_on_next_day():
    bars = _bars(symbols=("AAA",), n=10)
    cl = _closes(bars)
    before = ("AAA", cl[3] - pd.Timedelta(minutes=10), 0.5)
    after = ("AAA", cl[3] + pd.Timedelta(minutes=5), -0.8)
    base = _build(bars, _posts([before]))
    late = _build(bars, _posts([before, after]))
    cols = SOCIAL
    upto = base["close_utc"] <= cl[3]
    pd.testing.assert_frame_equal(base.loc[upto, cols].reset_index(drop=True), late.loc[upto, cols].reset_index(drop=True))
    b4, l4 = base[base["close_utc"] == cl[4]].iloc[0], late[late["close_utc"] == cl[4]].iloc[0]
    assert (b4["mentions"], l4["mentions"]) == (0, 1)
    assert l4["sent_ew"] == pytest.approx(-0.8)
    assert l4["bull_ratio"] == 0.0
    assert late[late["close_utc"] == cl[3]].iloc[0]["mentions"] == 1


def test_post_exactly_at_close_belongs_to_the_next_day():
    bars = _bars(symbols=("AAA",), n=8)
    cl = _closes(bars)
    f = _build(bars, _posts([("AAA", cl[4], 0.6)])).set_index("close_utc")
    assert f.loc[cl[4], "mentions"] == 0
    assert f.loc[cl[5], "mentions"] == 1


def test_posts_after_the_last_close_and_spam_or_dups_do_not_count():
    bars = _bars(symbols=("AAA",), n=8)
    cl = _closes(bars)
    posts = _posts([("AAA", cl[-1] + pd.Timedelta(hours=1), 0.9),
                    ("AAA", cl[2] - pd.Timedelta(hours=1), 0.9, True, False),
                    ("AAA", cl[2] - pd.Timedelta(hours=2), 0.9, False, True),
                    ("AAA", cl[2] - pd.Timedelta(hours=3), 0.2)])
    f = _build(bars, posts).set_index("close_utc")
    assert f["mentions"].sum() == 1 and f.loc[cl[2], "mentions"] == 1
    assert f.loc[cl[2], "bull_ratio"] == 1.0
    assert f.loc[cl[5], "bull_ratio"] == 0.5          # no polar posts: neutral default


def test_news_sent_uses_only_the_24h_strictly_before_the_close():
    bars = _bars(symbols=("AAA", "BBB"), n=8)
    cl = _closes(bars)
    news = _news([("AAA", cl[3] - pd.Timedelta(hours=2), 0.4), ("AAA", cl[3] - pd.Timedelta(hours=10), 0.8),
                  ("AAA", cl[3], -1.0),                                    # at the close: not yet known
                  ("AAA", cl[3] + pd.Timedelta(hours=1), -1.0),            # after the close: next day
                  ("AAA", cl[3] - pd.Timedelta(hours=30), -1.0),           # older than 24h
                  ("BBB", cl[3] - pd.Timedelta(hours=1), 0.9)])            # another symbol
    f = _build(bars, _posts([]).iloc[0:0], news)
    a = f[f["symbol"] == "AAA"].set_index("close_utc")
    assert a.loc[cl[3], "news_sent"] == pytest.approx(0.6)
    assert a.loc[cl[4], "news_sent"] == pytest.approx(-1.0)              # the +1h item, 23h before day 4's close
    assert a.loc[cl[2], "news_sent"] == pytest.approx(-1.0)              # the 30h-old item is 6h old for day 2
    assert a.loc[cl[1], "news_sent"] == 0.0


def test_target_aligns_with_the_next_trading_day_of_the_same_symbol():
    bars = _bars(symbols=("AAA", "BBB"), n=30, skip={("BBB", 20)})        # BBB has a day with no bar
    f = _build(bars, _posts([]).iloc[0:0])
    for sym in ("AAA", "BBB"):
        raw = bars[bars["symbol"] == sym].sort_values("close_utc").reset_index(drop=True)
        got = f[f["symbol"] == sym].sort_values("close_utc").reset_index(drop=True)
        exp = raw[raw["close_utc"].isin(got["close_utc"])].reset_index(drop=True)
        nxt = raw["close_utc"].shift(-1)[raw["close_utc"].isin(got["close_utc"])].reset_index(drop=True)
        assert len(got) == len(exp) > 20
        pd.testing.assert_series_equal(got["target_close_utc"], nxt, check_names=False, check_dtype=False)
        np.testing.assert_allclose(got["next_close"].iloc[:-1], raw["c"].shift(-1).iloc[-len(got):-1])
        np.testing.assert_allclose(got["y"].iloc[:-1], np.log(got["next_close"] / got["c"]).iloc[:-1])
        assert got["y"].iloc[-1] != got["y"].iloc[-1]                     # latest day: no next close yet
    b = f[f["symbol"] == "BBB"].set_index("close_utc")
    cl = _closes(bars, "BBB")
    i = [k for k, c in enumerate(cl) if c == _closes(bars, "AAA")[19]][0]
    assert b.loc[cl[i], "target_close_utc"] == cl[i + 1] == _closes(bars, "AAA")[21]      # skips the missing Monday
    assert cl[i + 1] - cl[i] == pd.Timedelta(days=4)
    fri = [c for c in _closes(bars, "AAA") if c.day_of_week == 4 and c in set(f["close_utc"])][0]
    a = f[f["symbol"] == "AAA"].set_index("close_utc")
    assert a.loc[fri, "target_close_utc"] - fri == pd.Timedelta(days=3)


def test_mention_z_and_sent_ew_3d_ignore_days_before_window_start():
    bars = _bars(symbols=("AAA",), n=20)
    cl = _closes(bars)
    ws = cl[10] - pd.Timedelta(hours=1)
    counts = [1, 3, 2, 5, 4, 2, 6, 1, 3, 2]
    inside = [("AAA", cl[10 + i] - pd.Timedelta(hours=1, minutes=k), 0.3 * (-1) ** k) for i, n in enumerate(counts) for k in range(n)]
    outside = [("AAA", cl[i] - pd.Timedelta(hours=1, minutes=k), 0.9) for i in range(10) for k in range(50)]
    with_pre = _build(bars, _posts(inside + outside), window_start=ws)
    only_in = _build(bars, _posts(inside), window_start=ws)
    assert (with_pre["close_utc"] >= ws).all() and len(with_pre) == 10
    pd.testing.assert_frame_equal(with_pre[SOCIAL], only_in[SOCIAL])
    lm = pd.Series(np.log1p(counts))
    exp = ((lm - lm.expanding(min_periods=3).mean()) / lm.expanding(min_periods=3).std()).fillna(0.0)
    np.testing.assert_allclose(with_pre["mention_z"], exp)
    assert (with_pre["mention_z"].iloc[:2] == 0).all() and with_pre["mention_z"].abs().max() < 3


def test_sent_ew_3d_is_a_mention_weighted_three_day_average():
    bars = _bars(symbols=("AAA",), n=12)
    cl = _closes(bars)
    posts = _posts([("AAA", cl[5] - pd.Timedelta(hours=1), 0.8)] * 3 + [("AAA", cl[6] - pd.Timedelta(hours=1), -0.4)]
                   + [("AAA", cl[8] - pd.Timedelta(hours=1), 0.1)])
    f = _build(bars, posts).set_index("close_utc")
    assert f.loc[cl[6], "sent_ew_3d"] == pytest.approx((3 * 0.8 - 0.4) / 4)
    assert f.loc[cl[7], "sent_ew_3d"] == pytest.approx((3 * 0.8 - 0.4) / 4)
    assert f.loc[cl[8], "sent_ew_3d"] == pytest.approx((-0.4 + 0.1) / 2)   # day 5 dropped out of the 3-day window
    assert f.loc[cl[10], "sent_ew_3d"] == pytest.approx(0.1)
    assert f.loc[cl[11], "sent_ew_3d"] == 0.0


def test_walk_forward_test_days_never_in_their_own_training_targets():
    frame, _ = _panel()
    d = frame.dropna(subset=["y"]).reset_index(drop=True)
    splits = list(walk_forward_splits(d["close_utc"], d["target_close_utc"], 3, 1))
    assert len(splits) >= 4
    for train, test in splits:
        t = d.loc[test, "close_utc"].iloc[0]
        assert not (train & test).any()
        assert (d.loc[train, "target_close_utc"] < t).all()
        assert t not in set(d.loc[train, "target_close_utc"])


def test_evaluate_daily_predictions_do_not_depend_on_unrealised_targets():
    frame, _ = _panel()
    _, base = evaluate_daily(frame, TZ, n_perm=0)
    days = np.sort(base["close_utc"].unique())
    cut = days[len(days) // 2]
    shifted = frame.copy()
    shifted.loc[shifted["target_close_utc"] >= cut, "y"] += 0.5        # targets that print on or after the cut
    _, alt = evaluate_daily(shifted, TZ, n_perm=0)
    m = base.merge(alt, on=["symbol", "close_utc"], suffixes=("", "_alt"))
    early, late = m[m["close_utc"] <= cut], m[m["close_utc"] > cut]
    assert len(early) and len(late)
    for model in ("ridge_price", "ridge_all"):
        np.testing.assert_allclose(early[model], early[model + "_alt"])
        assert not np.allclose(late[model], late[model + "_alt"])


def test_predict_next_day_one_row_per_symbol_for_the_latest_day():
    bars = _bars(n=30, skip={("BBB", 29)})                              # BBB's latest bar is a day older
    ws = _closes(bars)[10]
    frame = _build(bars, _random_posts(bars), window_start=ws)
    out = predict_next_day(frame)
    assert list(out.columns) == ["symbol", "exchange", "close_utc", "c", "pred_ret", "pred_price"]
    assert sorted(out["symbol"]) == list(SYMS)
    latest = frame.groupby("symbol")["close_utc"].max()
    for r in out.itertuples():
        assert r.close_utc == latest[r.symbol]
        assert r.c == frame[(frame["symbol"] == r.symbol) & (frame["close_utc"] == r.close_utc)].iloc[0]["c"]
        assert r.pred_price == pytest.approx(r.c * np.exp(r.pred_ret))
    assert latest["BBB"] < latest["AAA"]
    assert np.isfinite(out["pred_ret"]).all()
    assert (predict_next_day(frame, "random_walk")["pred_ret"] == 0).all()
    assert predict_next_day(frame, "ridge_price")["pred_ret"].notna().all()
    with pytest.raises(ValueError):
        predict_next_day(frame, "lgbm_all")


def test_evaluate_daily_end_to_end():
    frame, _ = _panel()
    assert frame.groupby("symbol").size().eq(15).all() and set(SENT_FEATS_1D) <= set(frame.columns)
    res, oos = evaluate_daily(frame, TZ, n_perm=20)
    assert {"n", "n_days", "models", "best_model", "mae", "rmse", "hit_rate", "model", "dm_test", "permutation", "note"} <= set(res)
    assert res["n"] == len(oos) > 0 and res["n"] == res["models"]["random_walk"]["n"]
    assert 1 <= res["n_days"] <= res["n"] and res["n"] == 3 * res["n_days"]
    assert set(res["models"]) == set(MODELS_1D)
    assert res["model"] in ("ridge_price", "ridge_all") and res["best_model"] in MODELS_1D
    for k in ("mae", "rmse", "hit_rate"):
        assert res[k] == res["models"][res["model"]][k]
    assert res["models"]["random_walk"]["rmse"] == pytest.approx(np.sqrt(np.mean(oos["y"] ** 2)) * 1e4)
    assert res["dm_test"]["vs"] == "random_walk" and 0 <= res["dm_test"]["p"] <= 1
    assert res["dm_test"]["model"] == res["model"] and res["dm_test"]["n_times"] == res["n_days"]
    perm = res["permutation"]
    assert len(perm["null"]) == 20 and 1 / 21 <= perm["p"] <= 1 and perm["real"] > 0
    assert perm["real"] == pytest.approx(np.mean((oos["ridge_all"] - oos["y"]) ** 2) * 1e8)
    assert isinstance(res["note"], str) and str(res["n"]) in res["note"]
    for col in ("exchange", "symbol", "close_utc", "target_close_utc", "c", "next_close", "y", *MODELS_1D):
        assert col in oos.columns
    assert (oos["random_walk"] == 0).all() and oos[list(MODELS_1D)].notna().all().all()
    assert (oos["target_close_utc"] > oos["close_utc"]).all()
    np.testing.assert_allclose(oos["y"], np.log(oos["next_close"] / oos["c"]))
    json.dumps(res)
    assert set(FEATURE_SETS_1D) == {"ridge_price", "ridge_all"}


def test_evaluate_daily_with_too_little_data_returns_an_empty_result():
    bars = _bars(n=12)
    frame = _build(bars, _posts([]).iloc[0:0], window_start=_closes(bars)[8])
    res, oos = evaluate_daily(frame, TZ, n_perm=5)
    assert res["n"] == 0 and res["n_days"] == 0 and oos.empty and res["permutation"] is None
    assert isinstance(res["note"], str)
