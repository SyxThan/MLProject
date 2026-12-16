"""Per-ATM statistical benchmarks (statsmodels): SARIMA and Holt-Winters ETS.
Each (ATM, origin) is fitted only on y[t0 - window + 1 .. t0], so no future data is used."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

SARIMA_ORDER = (1, 0, 1)
SARIMA_SEASONAL = (0, 1, 1, 7)


def _fit_one(y_hist: np.ndarray, H: int) -> dict:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            m = SARIMAX(y_hist, order=SARIMA_ORDER, seasonal_order=SARIMA_SEASONAL,
                        enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
            out["sarima"] = m.forecast(H)
        except Exception:                                   # fallback keeps the table complete
            out["sarima"] = np.tile(y_hist[-7:], 2)[:H]
        try:
            e = ExponentialSmoothing(y_hist, trend="add", damped_trend=True, seasonal="mul",
                                     seasonal_periods=7, initialization_method="estimated").fit()
            out["ets"] = e.forecast(H)
        except Exception:
            out["ets"] = np.tile(y_hist[-7:], 2)[:H]
    return out


def forecast_stats(Y: np.ndarray, atm_ids: list[str], atm_rows: list[int], origins: np.ndarray,
                   H: int = 7, window: int = 364, n_jobs: int = -1) -> dict[str, np.ndarray]:
    """Returns {model: array (len(atm_rows), len(origins), H)}."""
    jobs = [(i, j) for i in range(len(atm_rows)) for j in range(len(origins))]
    # multiplicative ETS needs y > 0 (imputed series contain no zeros by construction)
    res = Parallel(n_jobs=n_jobs)(
        delayed(_fit_one)(np.maximum(Y[atm_rows[i], max(0, o - window + 1):o + 1], 1e-3), H)
        for i, o in ((i, origins[j]) for i, j in jobs))
    out = {m: np.full((len(atm_rows), len(origins), H), np.nan) for m in ("sarima", "ets")}
    for (i, j), r in zip(jobs, res):
        for m in out:
            out[m][i, j] = np.clip(r[m], 0, None)
    return out


def stats_to_frame(preds: np.ndarray, X: pd.DataFrame, atm_ids_sub: list[str],
                   origins: np.ndarray) -> np.ndarray:
    """Align a (atm, origin, H) array to the rows of feature frame X."""
    ai = {a: i for i, a in enumerate(atm_ids_sub)}
    oi = {o: j for j, o in enumerate(origins)}
    return preds[X["atm_id"].map(ai).to_numpy(), X["origin_idx"].map(oi).to_numpy(),
                 X["horizon"].to_numpy() - 1]
