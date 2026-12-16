"""Turn point forecasts into planning inputs without summing daily quantiles.

Uncertainty model: 7-day vectors of out-of-sample RELATIVE residuals r_k = y_k / yhat_k - 1
taken as whole blocks (keeps the correlation across horizons) from the daily-origin backtest.
For each ATM and origin we draw S blocks -> S demand paths -> cumulative demand C_k.
  * MILP input  D_eff_k = Q_q(C_k) - Q_q(C_{k-1})   (cumulative quantile increments)
  * ROP inputs  mu_k = E[C_k],  sd_k = std(C_k)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

H = 7


def residual_blocks(fc_daily: pd.DataFrame, model: str, levels: pd.Series | None = None,
                    min_pred: float = 1e-6) -> np.ndarray:
    """(m, 7) out-of-sample residual blocks of `model` (rows with all 7 horizons observed).
    levels given  -> ADDITIVE residuals normalised by each ATM's train-period mean level,
                     r = (y - yhat) / level_atm  (bounded; recommended)
    levels None   -> relative residuals y / yhat - 1 (explode when yhat ~ 0; legacy)."""
    d = fc_daily[fc_daily["model"] == model]
    w_y = d.pivot_table(index=["atm_id", "origin_date"], columns="horizon", values="y_target")
    w_p = d.pivot_table(index=["atm_id", "origin_date"], columns="horizon", values="mean")
    w_o = d.pivot_table(index=["atm_id", "origin_date"], columns="horizon", values="y_obs", aggfunc="min")
    ok = w_o.sum(axis=1) == H
    if levels is None:
        ok &= w_p.min(axis=1) > min_pred
        return w_y[ok].to_numpy() / w_p[ok].to_numpy() - 1.0
    lv = levels.reindex(w_y[ok].index.get_level_values("atm_id")).to_numpy()[:, None]
    return (w_y[ok].to_numpy() - w_p[ok].to_numpy()) / lv


def point_matrix(fc_hold: pd.DataFrame, model: str, atm_ids: list[str],
                 origins: pd.DatetimeIndex, sf: float) -> np.ndarray:
    """(n_origins, n_atm, 7) point forecasts in mVND for the simulation origins."""
    d = fc_hold[fc_hold["model"] == model]
    w = d.pivot_table(index=["origin_date", "atm_id"], columns="horizon", values="mean")
    idx = pd.MultiIndex.from_product([origins, atm_ids], names=["origin_date", "atm_id"])
    w = w.reindex(idx)
    if w.isna().any().any():
        raise ValueError(f"missing forecasts for {model}")
    return w.to_numpy().reshape(len(origins), len(atm_ids), H) * sf


def planning_inputs(point: np.ndarray, blocks: np.ndarray | None, q: float,
                    n_scen: int, seed: int, level: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """point: (O, N, 7). blocks None => deterministic (oracle).
    level (N,) given => additive residual model: path = point + level * r (same units as point);
    otherwise relative: path = point * (1 + r)."""
    if blocks is None:
        c = np.cumsum(point, axis=-1)
        return {"D_eff": point.copy(), "mu_cum": c, "sd_cum": np.zeros_like(c), "point": point}
    rng = np.random.default_rng(seed)
    O, N, _ = point.shape
    idx = rng.integers(0, len(blocks), size=(O, N, n_scen))
    if level is None:
        paths = point[:, :, None, :] * (1.0 + blocks[idx])
    else:
        paths = point[:, :, None, :] + np.asarray(level)[None, :, None, None] * blocks[idx]
    paths = np.clip(paths, 0, None)                                        # (O,N,S,7)
    cum = np.cumsum(paths, axis=-1)
    qc = np.quantile(cum, q, axis=2)                                        # (O,N,7)
    D_eff = np.diff(qc, axis=-1, prepend=0.0)
    return {"D_eff": np.clip(D_eff, 0, None), "mu_cum": cum.mean(axis=2),
            "sd_cum": cum.std(axis=2), "point": point}
