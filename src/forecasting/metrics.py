"""Point-forecast metrics, grouped reports and significance tests."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def point_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    denom = np.abs(y) + np.abs(p)
    return {
        "MAE": np.mean(np.abs(e)),
        "RMSE": np.sqrt(np.mean(e ** 2)),
        "WAPE": np.sum(np.abs(e)) / np.sum(np.abs(y)) * 100,
        "sMAPE": np.mean(np.where(denom > 0, 2 * np.abs(e) / denom, 0)) * 100,
        "Bias%": np.sum(e) / np.sum(np.abs(y)) * 100,
        "n": len(y),
    }


def metric_table(fc: pd.DataFrame, by: list[str] | None = None,
                 y: str = "y_target", p: str = "mean") -> pd.DataFrame:
    """fc: long forecasts with column `model`; only rows with observed targets are scored."""
    d = fc[fc["y_obs"]]
    keys = ["model"] + (by or [])
    rows = [{**dict(zip(keys, k if isinstance(k, tuple) else (k,))), **point_metrics(g[y], g[p])}
            for k, g in d.groupby(keys, sort=True)]
    return pd.DataFrame(rows)


def wape_by_origin(fc: pd.DataFrame, model: str) -> pd.Series:
    d = fc[fc["y_obs"] & (fc["model"] == model)]
    g = d.assign(ae=(d["mean"] - d["y_target"]).abs()).groupby("origin_date")
    return g["ae"].sum() / g["y_target"].sum() * 100


def _paired_origin_table(fc: pd.DataFrame, model_a: str, model_b: str) -> pd.DataFrame:
    """Per-origin sums of |e| and y on the rows BOTH models forecast (common support)."""
    d = fc[fc["y_obs"] & fc["model"].isin([model_a, model_b])]
    d = d.assign(ae=(d["mean"] - d["y_target"]).abs())
    key = ["atm_id", "origin_date", "target_date"]
    w = d.pivot_table(index=key, columns="model", values="ae").dropna()
    y = d.drop_duplicates(key).set_index(key)["y_target"].reindex(w.index)
    t = pd.DataFrame({"ae_a": w[model_a], "ae_b": w[model_b], "y": y}).groupby(level="origin_date").sum()
    return t


def bootstrap_wape_diff(fc: pd.DataFrame, model_a: str, model_b: str,
                        reps: int = 2000, seed: int = 42) -> dict:
    """Paired bootstrap over forecast origins of WAPE(a) - WAPE(b). Negative => a better.
    p-value uses the +1 correction, so it is never exactly 0."""
    t = _paired_origin_table(fc, model_a, model_b)
    a, b, y = t["ae_a"].to_numpy(), t["ae_b"].to_numpy(), t["y"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(t), size=(reps, len(t)))
    diffs = (a[idx].sum(1) - b[idx].sum(1)) / y[idx].sum(1) * 100
    point = (a.sum() - b.sum()) / y.sum() * 100
    tail = min((diffs >= 0).sum(), (diffs <= 0).sum())
    return {"model_a": model_a, "model_b": model_b, "wape_diff": point,
            "ci_low": np.percentile(diffs, 2.5), "ci_high": np.percentile(diffs, 97.5),
            "p_value": min(1.0, 2 * (tail + 1) / (reps + 1)), "n_origins": len(t)}


def sign_flip_test(fc: pd.DataFrame, model_a: str, model_b: str, max_exact: int = 16,
                   reps: int = 20000, seed: int = 42) -> dict:
    """Paired randomisation (sign-flip) test on per-origin WAPE differences: under H0 the
    sign of each origin's difference is exchangeable. Exact for <= max_exact origins.
    Makes no i.i.d.-resampling assumption, suited to only 12 weekly origins."""
    t = _paired_origin_table(fc, model_a, model_b)
    d = ((t["ae_a"] - t["ae_b"]) / t["y"] * 100).to_numpy()
    n = len(d)
    obs = abs(d.mean())
    if n <= max_exact:
        signs = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) * 2 - 1
        null = np.abs((signs * d).mean(1))
        p = (null >= obs - 1e-12).mean()
    else:
        rng = np.random.default_rng(seed)
        signs = rng.choice([-1, 1], size=(reps, n))
        p = ((np.abs((signs * d).mean(1)) >= obs - 1e-12).sum() + 1) / (reps + 1)
    return {"model_a": model_a, "model_b": model_b, "mean_origin_diff": d.mean(),
            "origins_a_better": int((d < 0).sum()), "n_origins": n, "p_value": float(p)}


def holm(p_values) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (family-wise error control)."""
    p = np.asarray(p_values, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        adj[i] = run
    return adj


def diebold_mariano(fc: pd.DataFrame, model_a: str, model_b: str,
                    horizon: int | None = None, max_lag: int = 6) -> dict:
    """DM test with absolute loss. The loss differential is averaged over ATMs (and over
    horizons when `horizon` is None) per target date, giving one value per consecutive
    target day. Long-run variance: Newey-West with Bartlett weights and autocovariances
    divided by T (guarantees a non-negative estimate); Harvey-Leybourne-Newbold small-sample
    correction. Negative statistic => model_a better."""
    d = fc[fc["y_obs"] & fc["model"].isin([model_a, model_b])]
    if horizon is not None:
        d = d[d["horizon"] == horizon]
    d = d.assign(ae=(d["mean"] - d["y_target"]).abs())
    w = d.pivot_table(index=["target_date", "origin_date", "atm_id"], columns="model",
                      values="ae").dropna()
    dl = (w[model_a] - w[model_b]).groupby(level="target_date").mean().to_numpy()
    T = len(dl)
    dbar = dl.mean()
    L = min(max_lag, T - 1)
    e = dl - dbar
    gamma = [np.sum(e[k:] * e[:T - k]) / T for k in range(L + 1)]
    lrv = gamma[0] + 2 * sum((1 - k / (L + 1)) * gamma[k] for k in range(1, L + 1))
    h = L + 1
    hln = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    stat = dbar / np.sqrt(lrv / T) * hln if lrv > 0 else np.nan
    return {"model_a": model_a, "model_b": model_b,
            "horizon": "pooled" if horizon is None else horizon, "T_days": T,
            "mean_loss_diff": dbar, "DM_stat": stat,
            "p_value": 2 * stats.t.sf(abs(stat), df=T - 1)}


def quantile_table(fc: pd.DataFrame, by: list[str] | None = None,
                   quantiles=(0.5, 0.8, 0.9)) -> pd.DataFrame:
    """Pinball loss (scaled by mean |y| -> comparable across views) and empirical coverage."""
    d = fc[fc["y_obs"] & fc["p90"].notna()]
    keys = ["model"] + (by or [])
    rows = []
    for k, g in d.groupby(keys, sort=True):
        y = g["y_target"].to_numpy()
        row = dict(zip(keys, k if isinstance(k, tuple) else (k,)))
        for q in quantiles:
            p = g[f"p{int(round(q * 100))}"].to_numpy()
            e = y - p
            row[f"pinball_{q}"] = np.mean(np.maximum(q * e, (q - 1) * e))
            row[f"sPinball_{q}%"] = row[f"pinball_{q}"] / np.mean(np.abs(y)) * 100
            row[f"coverage_{q}"] = np.mean(y <= p)
        row["n"] = len(g)
        rows.append(row)
    return pd.DataFrame(rows)
