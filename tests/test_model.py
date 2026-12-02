import numpy as np
import pandas as pd

from senti.features.aggregate import NEWS_FEATS, SOCIAL_FEATS, social_features
from senti.model.train import PRICE_FEATS, dm_test, metrics, run_walk_forward, walk_forward_splits
from senti.signals.position import suggest_position


def _panel(n_times=40, syms=("A", "B", "C"), seed=0):
    rng = np.random.default_rng(seed)
    times = pd.date_range("2026-11-23 02:00", periods=n_times, freq="h", tz="UTC")
    rows = []
    for s in syms:
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.005, n_times)))
        for i, t in enumerate(times):
            row = {"exchange": "HK", "symbol": s, "close_utc": t, "c": c[i]}
            for f in PRICE_FEATS + SOCIAL_FEATS + NEWS_FEATS:
                row[f] = rng.normal()
            rows.append(row)
    d = pd.DataFrame(rows).sort_values(["symbol", "close_utc"])
    d["next_close"] = d.groupby("symbol")["c"].shift(-1)
    d["target_close_utc"] = d.groupby("symbol")["close_utc"].shift(-1)
    d["y"] = np.log(d["next_close"] / d["c"])
    return d.dropna(subset=["y"]).reset_index(drop=True)


def test_splits_never_overlap_and_respect_embargo():
    d = _panel()
    for train, test in walk_forward_splits(d["close_utc"], d["target_close_utc"], 10, 1):
        t = d.loc[test, "close_utc"].iloc[0]
        assert not (train & test).any()
        # every training target was realised strictly before the test bar's close (1-bar embargo)
        assert (d.loc[train, "target_close_utc"] < t).all()


def test_walk_forward_has_no_future_rows():
    d = _panel()
    oos = run_walk_forward(d, 10, 1)
    assert oos["close_utc"].min() >= np.sort(d["close_utc"].unique())[10]
    assert set(["random_walk", "ridge_all", "lgbm_all", "p_up"]).issubset(oos.columns)


def test_random_walk_baseline_mae_matches_manual():
    y = np.array([0.01, -0.02, 0.005])
    m = metrics(y, np.zeros(3))
    assert abs(m["mae"] - np.mean(np.abs(y)) * 1e4) < 1e-9
    assert np.isnan(m["hit_rate"])


def test_dm_test_sign():
    y = np.random.default_rng(1).normal(0, 0.01, 200)
    good = y + np.random.default_rng(2).normal(0, 0.001, 200)
    assert dm_test(y, good, np.zeros(200))["stat"] < 0


def test_no_lookahead_in_social_features():
    closes = pd.date_range("2026-11-23 02:00", periods=10, freq="h", tz="UTC")
    bars = pd.DataFrame({"close_utc": closes})
    posts = pd.DataFrame({
        "ts_utc": [closes[2] - pd.Timedelta(minutes=10), closes[5] + pd.Timedelta(minutes=5)],
        "sent": [0.8, -0.9], "likes": [1, 1], "reposts": [0, 0], "views": [0, 0], "author_followers": [np.nan, np.nan],
        "is_spam": [False, False], "is_dup": [False, False], "source": ["lihkg", "lihkg"],
    })
    a = social_features(bars, posts, ["lihkg", "telegram"])
    # a post made after bar 5 closed must not change bar 5 or earlier
    posts2 = posts.copy()
    posts2.loc[1, "sent"] = 0.9
    b = social_features(bars, posts2, ["lihkg", "telegram"])
    assert a.loc[:5, "sent_decay"].equals(b.loc[:5, "sent_decay"])
    assert a.loc[2, "mentions"] == 1 and a.loc[6, "mentions"] == 1


def test_empty_bar_kept_with_flag():
    closes = pd.date_range("2026-11-23 02:00", periods=5, freq="h", tz="UTC")
    posts = pd.DataFrame(columns=["ts_utc", "sent", "likes", "reposts", "views", "author_followers", "is_spam", "is_dup", "source"])
    posts["ts_utc"] = pd.to_datetime(posts["ts_utc"], utc=True)
    posts[["is_spam", "is_dup"]] = posts[["is_spam", "is_dup"]].astype(bool)
    f = social_features(pd.DataFrame({"close_utc": closes}), posts, ["naver", "daum"])
    assert len(f) == 5 and (f["has_social"] == 0).all() and (f["sent_decay"] == 0).all()


def test_flat_when_edge_below_cost():
    p = suggest_position(100, 0.001, 0.6, 0.2, [{"price": 98}], [{"price": 103}], atr=1.0, cost_bps=20)
    assert p.side == "Flat"


def test_stop_and_target_on_correct_sides():
    sup, res = [{"price": 99}, {"price": 97}], [{"price": 104}, {"price": 108}]
    p = suggest_position(100, 0.01, 0.7, 0.3, sup, res, atr=1.0)
    assert p.side == "Long" and p.stop < 100 < p.target and p.rr >= 1.5
    q = suggest_position(100, -0.01, 0.3, -0.3, [{"price": 96}, {"price": 92}], [{"price": 101}], atr=1.0)
    assert q.side == "Short" and q.target < 100 < q.stop


def test_prepare_matches_hk_posts_without_board_ticker():
    from senti.config import load_settings
    from senti.nlp.prepare import prepare_posts

    posts = pd.DataFrame({
        "post_id": ["a", "b", "c"], "source": ["telegram", "lihkg", "naver"], "exchange": ["HK", "HK", "KR"],
        "ticker": [None, None, "005930"], "text": ["#腾讯 业绩超预期", "阿里今日插水", "삼전 가즈아"],
        "ts_utc": pd.to_datetime(["2026-12-01T01:00Z"] * 3, utc=True), "likes": [1, 2, 3], "dislikes": [np.nan] * 3,
        "replies": [np.nan] * 3, "reposts": [np.nan] * 3, "views": [10, np.nan, 5], "author_id": ["x", "y", "z"],
        "author_followers": [8700, np.nan, np.nan], "url": ["u"] * 3, "context": ["", "", ""],
    })
    posts["ticker"] = posts["ticker"].astype("str")  # pandas string dtype turns None into NaN
    out = prepare_posts(posts, load_settings())
    assert sorted(out["ticker"]) == ["005930", "0700", "9988"]


def test_mention_z_baseline_ignores_bars_before_scrape_window():
    closes = pd.date_range("2026-11-01 02:00", periods=60, freq="h", tz="UTC")
    start = closes[41]
    ts = [closes[i] - pd.Timedelta(minutes=5) for i in range(41, 60) for _ in range(3)]
    posts = pd.DataFrame({"ts_utc": ts, "sent": 0.1, "likes": 0, "reposts": 0, "views": 0, "author_followers": np.nan,
                          "is_spam": False, "is_dup": False, "source": "naver"})
    f = social_features(pd.DataFrame({"close_utc": closes}), posts, ["naver", "daum"], window_start=start)
    # constant 3 posts per bar inside the window: no abnormal buzz once the baseline has warmed up
    assert (f["mention_z"].iloc[48:].abs() < 1e-9).all()
    # without the window, the 40 empty pre-window bars make every in-window bar look abnormal
    g = social_features(pd.DataFrame({"close_utc": closes}), posts, ["naver", "daum"])
    assert (g["mention_z"].iloc[48:] > 1).all()


def test_edge_gate_needs_all_three_checks():
    from senti.model.train import edge_gate
    pre = {"ridge_all": 100.0, "random_walk": 110.0}
    ok = edge_gate(pre, {"stat": -2.5, "p": 0.01}, {"ridge_all": 90.0, "random_walk": 95.0}, "ridge_all")
    assert ok["passed"]
    assert not edge_gate(pre, {"stat": -1.0, "p": 0.3}, {"ridge_all": 90.0, "random_walk": 95.0}, "ridge_all")["passed"]
    assert not edge_gate(pre, {"stat": -2.5, "p": 0.01}, {"ridge_all": 99.0, "random_walk": 95.0}, "ridge_all")["passed"]
    # momentum beating the random walk does not open positions for a ridge model that did not
    assert not edge_gate({"ridge_all": 120.0, "momentum": 90.0, "random_walk": 110.0}, {"stat": -2.5, "p": 0.01},
                         {"ridge_all": 90.0, "random_walk": 95.0}, "ridge_all")["passed"]


def test_dm_test_small_sample_correction_and_degenerate_input():
    from senti.model.train import dm_test
    rng = np.random.default_rng(0)
    y = rng.normal(0, 1, 40)
    out = dm_test(y, y * 0.0 + 0.5, y * 0.0)
    assert out["stat"] > 0 and 0 <= out["p"] <= 1 and out["n_times"] == 40
    assert dm_test(y[:2], y[:2], y[:2])["p"] == 1.0
