"""n+1 prediction with walk-forward out-of-sample validation.

Target: y = ln(C[n+1] / C[n]) for the next 60m bar of the same stock. The predicted
price is C[n] * exp(y_hat).

Validation: expanding window over bar times. To predict at bar time t, a model may only
train on rows whose target was already realised one bar before t (1-bar embargo).
The last trading day of each exchange is reported separately as a hold-out, scored
with the model chosen on the earlier out-of-sample rows.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy import stats
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from senti.features.aggregate import NEWS_FEATS, SOCIAL_FEATS

log = logging.getLogger(__name__)

PRICE_FEATS = ["ret_1", "ret_3", "ret_6", "rsi_14", "atr_pct", "vol_z", "hl_range_pct", "bar_of_day"]
FEATURE_SETS = {
    "price": PRICE_FEATS,
    "price+social": PRICE_FEATS + SOCIAL_FEATS,
    "price+news": PRICE_FEATS + NEWS_FEATS,
    "all": PRICE_FEATS + SOCIAL_FEATS + NEWS_FEATS,
}
ALPHAS = np.logspace(-1, 3.5, 12)


def ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS))


def lgbm():
    return LGBMRegressor(n_estimators=150, learning_rate=0.03, max_depth=3, num_leaves=7, min_child_samples=20,
                         reg_lambda=5.0, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=0)


LEARNED = {
    "ridge_price": (ridge, "price"),
    "ridge_social": (ridge, "price+social"),
    "ridge_news": (ridge, "price+news"),
    "ridge_all": (ridge, "all"),
    "lgbm_all": (lgbm, "all"),
}


def walk_forward_splits(close_utc: pd.Series, target_close_utc: pd.Series, min_train_times: int = 12, embargo: int = 1,
                        min_rows: int = 20):
    """Yield (train_mask, test_mask) per unique bar time, with an embargo on realised targets."""
    times = np.sort(close_utc.unique())
    for k in range(min_train_times, len(times)):
        cutoff = times[k - embargo] if embargo > 0 else times[k]
        train = (target_close_utc <= cutoff).to_numpy()
        test = (close_utc == times[k]).to_numpy()
        if train.sum() >= min_rows and test.any():
            yield train, test


def _xy(d: pd.DataFrame, feats: list[str]):
    return d[feats].astype(float).fillna(0.0).to_numpy(), d["y"].to_numpy()


def run_walk_forward(d: pd.DataFrame, min_train_times: int, embargo: int, models=LEARNED) -> pd.DataFrame:
    """Out-of-sample predicted log-returns for every model (+ baselines, + p_up)."""
    d = d.reset_index(drop=True)
    preds = {m: np.full(len(d), np.nan) for m in list(models) + ["random_walk", "momentum", "p_up"]}
    for train, test in walk_forward_splits(d["close_utc"], d["target_close_utc"], min_train_times, embargo):
        tr, te = d[train], d[test]
        idx = np.where(test)[0]
        preds["random_walk"][idx] = 0.0
        preds["momentum"][idx] = te["ret_1"].fillna(0).to_numpy()
        for name, (factory, fs) in models.items():
            X, y = _xy(tr, FEATURE_SETS[fs])
            m = factory().fit(X, y)
            preds[name][idx] = m.predict(_xy(te, FEATURE_SETS[fs])[0])
        X, y = _xy(tr, FEATURE_SETS["all"])
        if len(np.unique(y > 0)) == 2:
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=500)).fit(X, y > 0)
            preds["p_up"][idx] = clf.predict_proba(_xy(te, FEATURE_SETS["all"])[0])[:, 1]
    out = d[["exchange", "symbol", "close_utc", "target_close_utc", "c", "next_close", "y"]].copy()
    for k, v in preds.items():
        out[k] = v
    return out.dropna(subset=["random_walk"]).reset_index(drop=True)


def metrics(y: np.ndarray, pred: np.ndarray, times: np.ndarray | None = None) -> dict:
    """Errors in basis points of return (scale-free across HKD/KRW), plus direction stats.

    Rows of the same bar time are strongly correlated across stocks, so with ``times`` the hit-rate
    p-value uses one effective observation per bar time instead of one per row."""
    e = (pred - y) * 1e4
    ape = np.abs(np.exp(pred) - np.exp(y)) / np.exp(y) * 100
    nz = (pred != 0) & (y != 0)
    hit = (np.sign(pred[nz]) == np.sign(y[nz])).astype(float)
    hits, n_dir = int(hit.sum()), int(nz.sum())
    n_eff, k_eff = n_dir, hits
    if times is not None and n_dir:
        per_time = pd.Series(hit).groupby(np.asarray(times)[nz]).mean()
        n_eff = int(len(per_time))
        k_eff = int(round(per_time.mean() * n_eff))
    ic = stats.spearmanr(pred, y).statistic if np.std(pred) > 0 else np.nan
    return {
        "mae": float(np.mean(np.abs(e))), "rmse": float(np.sqrt(np.mean(e ** 2))), "mape": float(np.mean(ape)),
        "hit_rate": hits / n_dir if n_dir else float("nan"),
        "hit_p": float(stats.binomtest(k_eff, n_eff, 0.5, alternative="greater").pvalue) if n_eff else float("nan"),
        "n_eff": n_eff,
        "ic": float(ic) if ic == ic else float("nan"), "n": int(len(y)),
    }


def dm_test(y: np.ndarray, pred: np.ndarray, base: np.ndarray, lag: int = 1, times: np.ndarray | None = None) -> dict:
    """Diebold-Mariano on squared errors (negative stat = model beats the baseline), HAC variance.

    With ``times`` the loss differential is first averaged per bar time, so the test runs on a
    time series instead of on cross-sectionally correlated panel rows."""
    d = (pred - y) ** 2 - (base - y) ** 2
    if times is not None:
        d = pd.Series(d).groupby(np.asarray(times)).mean().sort_index().to_numpy()
    n = len(d)
    dc = d - d.mean()
    var = np.sum(dc ** 2) / n
    for k in range(1, lag + 1):
        var += 2 * (1 - k / (lag + 1)) * np.sum(dc[k:] * dc[:-k]) / n
    if n < 3 or not var > 0:
        return {"stat": 0.0, "p": 1.0, "n_times": int(n)}
    stat = d.mean() / np.sqrt(var / n)
    # Harvey-Leybourne-Newbold small-sample correction, Student-t with n-1 df (only ~30-40 bar times here)
    h = lag + 1
    stat *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return {"stat": float(stat), "p": float(2 * stats.t.sf(abs(stat), df=n - 1)), "n_times": int(n)}


EDGE_ALPHA = 0.05


def edge_gate(pre_rmse: dict, dm: dict, holdout_rmse: dict | None, model: str) -> dict:
    """Does ``model`` (the learned model positions would be built from) have a validated edge?

    All three must hold: it beat the random walk on the pre-hold-out rows it was selected on, its
    Diebold-Mariano test against the random walk is negative and significant, and it did not lose
    to the random walk on the untouched hold-out day."""
    checks = {
        "beats_rw_pre_holdout": bool(pre_rmse.get(model, np.inf) < pre_rmse.get("random_walk", -np.inf)),
        "dm_significant": bool(dm.get("stat", 0) < 0 and dm.get("p", 1) < EDGE_ALPHA),
        "holdout_not_worse": bool(holdout_rmse is not None and holdout_rmse.get(model, np.inf) <= holdout_rmse.get("random_walk", -np.inf)),
    }
    return {"model": model, "alpha": EDGE_ALPHA, **checks, "passed": all(checks.values())}


def permutation_test(d: pd.DataFrame, min_train_times: int, embargo: int, n_perm: int = 100, seed: int = 0) -> dict:
    """Shuffle sentiment features jointly across rows and re-run ridge_all; compare OOS MSE."""
    rng = np.random.default_rng(seed)
    sent_cols = SOCIAL_FEATS + NEWS_FEATS
    model = {"ridge_all": LEARNED["ridge_all"]}

    def mse(frame):
        o = run_walk_forward(frame, min_train_times, embargo, model)
        return float(np.mean((o["ridge_all"] - o["y"]) ** 2) * 1e8)

    real = mse(d)
    null = []
    for _ in range(n_perm):
        p = d.copy()
        perm = rng.permutation(len(p))
        p[sent_cols] = p[sent_cols].to_numpy()[perm]
        null.append(mse(p))
    p_val = (1 + sum(n <= real for n in null)) / (1 + n_perm)
    return {"metric": "OOS MSE (bps^2), ridge_all; lower is better", "real": real, "null": null, "p": float(p_val)}


def evaluate_exchange(d: pd.DataFrame, tz: str, min_train_times: int, embargo: int, n_perm: int = 100) -> tuple[dict, pd.DataFrame]:
    oos = run_walk_forward(d, min_train_times, embargo)
    local_day = oos["close_utc"].dt.tz_convert(tz).dt.date
    hold = local_day == local_day.max()
    pre = oos[~hold]
    names = ["random_walk", "momentum"] + list(LEARNED)
    res = {"n_obs": int(len(oos)), "n_train_rows": int(len(d)), "unit": "bps of return"}
    t = oos["close_utc"].to_numpy()
    res["models"] = {m: metrics(oos["y"].to_numpy(), oos[m].to_numpy(), t) for m in names}
    pre_rmse = {m: metrics(pre["y"].to_numpy(), pre[m].to_numpy())["rmse"] for m in names} if len(pre) else {}
    best = min(pre_rmse, key=pre_rmse.get) if pre_rmse else "ridge_all"
    best_learned = min(LEARNED, key=lambda m: pre_rmse.get(m, np.inf)) if pre_rmse else "ridge_all"
    res["best_model"], res["best_learned_model"] = best, best_learned
    pu = oos["p_up"].dropna()
    pu = pu[oos.loc[pu.index, "y"] != 0]          # zero returns are neither up nor down
    yy = oos.loc[pu.index, "y"]
    res["direction_model"] = {"name": "logit_dir", "hit_rate": float(((pu > 0.5) == (yy > 0)).mean()) if len(pu) else float("nan"), "n": int(len(pu))}
    res["ablation"] = [
        {"features": fs, **{k: v for k, v in metrics(oos["y"].to_numpy(), oos[m].to_numpy()).items() if k in ("mae", "rmse", "hit_rate", "ic")}}
        for m, fs in (("ridge_price", "price"), ("ridge_social", "price+social"), ("ridge_news", "price+news"), ("ridge_all", "all"))
    ]
    res["dm_test"] = {"model": best_learned, "vs": "random_walk",
                      **dm_test(oos["y"].to_numpy(), oos[best_learned].to_numpy(), oos["random_walk"].to_numpy(), times=t)}
    h = oos[hold]
    res["holdout"] = {"model": best_learned, "day": str(local_day.max()),
                      **metrics(h["y"].to_numpy(), h[best_learned].to_numpy(), h["close_utc"].to_numpy())} if len(h) else None
    h_rmse = {m: metrics(h["y"].to_numpy(), h[m].to_numpy())["rmse"] for m in (best_learned, "random_walk")} if len(h) else None
    res["edge"] = edge_gate(pre_rmse, res["dm_test"], h_rmse, best_learned)
    res["validated_edge"] = res["edge"]["passed"]
    res["permutation"] = permutation_test(d, min_train_times, embargo, n_perm) if n_perm else None
    oos["is_holdout"] = hold.to_numpy()
    return res, oos


def fit_final(d: pd.DataFrame, model_name: str):
    """Fit on every row with a realised target; returns (regressor, feature list, direction classifier)."""
    factory, fs = LEARNED[model_name]
    X, y = _xy(d, FEATURE_SETS[fs])
    reg = factory().fit(X, y)
    Xa, _ = _xy(d, FEATURE_SETS["all"])
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=500)).fit(Xa, y > 0)
    return reg, FEATURE_SETS[fs], clf
