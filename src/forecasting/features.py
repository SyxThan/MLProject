"""Direct multi-horizon features.

For forecast origin t0 (last observed day) and horizon h (target = t0 + h, h = 1..7):
  * origin lags   lag_o{k}  = y[t0 - k]                 (k >= 0)
  * same-weekday  sdw_{k}   = y[target - 7k], k >= 1    (valid because h <= 7 => target-7 <= t0)
  * rolling mean/std/median over windows ending at t0
  * calendar features of the TARGET date (known in advance)
Every y-derived value has date <= t0 (tests/test_leakage.py). Values are divided by
`scale` = mean(y[t0-27..t0]) so one global model fits ATMs of different size.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

ORIGIN_LAGS = [0, 1, 2, 3, 4, 5, 6, 13, 27]
SDW_LAGS = [1, 2, 3, 4, 5, 6, 7, 8]
ROLL_WINDOWS = [7, 14, 28]
SCALE_WINDOW = 28
MAX_H = 7
CAL_COLS = ["day_of_week", "day_of_month", "month", "is_weekend", "is_holiday_gb",
            "days_to_holiday", "days_from_holiday", "days_to_christmas", "days_since_christmas"]


def to_wide(df: pd.DataFrame, value: str = "y") -> tuple[np.ndarray, pd.DatetimeIndex, list[str]]:
    w = df.pivot(index="atm_id", columns="date", values=value)
    w = w.loc[sorted(w.index, key=lambda s: int(s[1:]) if s[1:].isdigit() else s)]
    return w.to_numpy(dtype=float), pd.DatetimeIndex(w.columns), list(w.index)


def _rolling(Y: np.ndarray, w: int, fn) -> np.ndarray:
    """R[:, t] = fn(Y[:, t-w+1 .. t]); NaN for t < w-1."""
    out = np.full_like(Y, np.nan)
    win = sliding_window_view(Y, w, axis=1)          # (n, T-w+1, w)
    out[:, w - 1:] = fn(win, axis=-1)
    return out


def origin_grid(dates: pd.DatetimeIndex, first: str | pd.Timestamp, last: str | pd.Timestamp,
                step: int = 1, min_history: int = 56, horizon: int = MAX_H,
                require_target: bool = True) -> np.ndarray:
    """Origin indices t0 with first <= t0 <= last (step days); optionally t0+horizon in data."""
    lo = max(dates.get_loc(pd.Timestamp(first)), min_history - 1)
    hi = dates.get_loc(pd.Timestamp(last))
    if require_target:
        hi = min(hi, len(dates) - 1 - horizon)
    return np.arange(lo, hi + 1, step)


def build_features(Y: np.ndarray, dates: pd.DatetimeIndex, atm_ids: list[str],
                   origins: np.ndarray, cal: pd.DataFrame | None = None,
                   horizons=range(1, MAX_H + 1), normalise: bool = True,
                   obs: np.ndarray | None = None) -> pd.DataFrame:
    """One row per (atm, origin, horizon). Target columns y_target/y_obs are NaN/False when the
    target date lies beyond the data (pure inference)."""
    n, T = Y.shape
    horizons = np.asarray(list(horizons))
    if origins.min() < max(max(ORIGIN_LAGS), SCALE_WINDOW - 1, 7 * max(SDW_LAGS) - 1):
        raise ValueError("origin has too little history")
    roll = {}
    for w in ROLL_WINDOWS:
        roll[f"rmean_{w}"] = _rolling(Y, w, np.mean)
        roll[f"rstd_{w}"] = _rolling(Y, w, np.std)
        roll[f"rmed_{w}"] = _rolling(Y, w, np.median)
    scale_arr = roll["rmean_28"]

    a, o, h = np.meshgrid(np.arange(n), origins, horizons, indexing="ij")
    a, o, h = a.ravel(), o.ravel(), h.ravel()
    tgt = o + h
    scale = scale_arr[a, o] if normalise else np.ones(len(a))

    cols = {
        "atm_id": np.asarray(atm_ids)[a], "atm_idx": a,
        "origin_idx": o, "target_idx": tgt, "horizon": h,
        "origin_date": dates[o],
        "target_date": dates[0] + pd.to_timedelta(tgt, unit="D"),
        "scale": scale,
    }
    for k in ORIGIN_LAGS:
        cols[f"lag_o{k}"] = Y[a, o - k] / scale
    for k in SDW_LAGS:
        cols[f"sdw_{k}"] = Y[a, tgt - 7 * k] / scale
    cols["sdw_mean_4"] = np.mean([cols[f"sdw_{k}"] for k in range(1, 5)], axis=0)
    cols["sdw_mean_8"] = np.mean([cols[f"sdw_{k}"] for k in SDW_LAGS], axis=0)
    for name, R in roll.items():
        cols[name] = R[a, o] / scale
    in_data = tgt < T
    safe = np.where(in_data, tgt, 0)
    cols["y_target"] = np.where(in_data, Y[a, safe], np.nan)
    cols["y_obs"] = in_data & (obs[a, safe] if obs is not None else True)
    out = pd.DataFrame(cols)
    out["y_target_norm"] = out["y_target"] / out["scale"]
    if cal is not None:
        out = out.merge(cal[["date"] + CAL_COLS].rename(columns={"date": "target_date"}),
                        on="target_date", how="left")
    return out


def feature_columns(df: pd.DataFrame) -> list[str]:
    y_cols = [c for c in df.columns if c.startswith(("lag_o", "sdw_", "rmean_", "rstd_", "rmed_"))]
    return y_cols + ["horizon"] + [c for c in CAL_COLS if c in df.columns]
