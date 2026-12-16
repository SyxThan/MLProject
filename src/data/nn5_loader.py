"""Load NN5 daily (Monash .ts/.tsf format) and impute using past information only."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def read_tsf(path: str | Path, date_offset_days: int = 0) -> pd.DataFrame:
    """Return long frame: atm_id, date, y (NaN where the file has '?').
    `date_offset_days` shifts every timestamp (NN5 calendar alignment, see config)."""
    records = []
    in_data = False
    with open(path, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.lower() == "@data":
                in_data = True
                continue
            if not in_data:
                continue
            name, start, values = line.split(":", 2)
            start_date = pd.Timestamp(start.split(" ")[0]) + pd.Timedelta(days=date_offset_days)
            y = np.array([np.nan if v == "?" else float(v) for v in values.split(",")])
            dates = pd.date_range(start_date, periods=len(y), freq="D")
            records.append(pd.DataFrame({"atm_id": name, "date": dates, "y": y}))
    return pd.concat(records, ignore_index=True)


def impute_past_only(
    df: pd.DataFrame, zeros_as_missing: bool = True, max_lookback_weeks: int = 4
) -> pd.DataFrame:
    """Fill gaps with the median of the last `max_lookback_weeks` observed same-weekday
    values strictly before the date (fallback: median of the past 28 observed days).
    Adds `y_raw` and `is_imputed`. Never looks at the future.
    """
    out = df.sort_values(["atm_id", "date"]).copy()
    out["y_raw"] = out["y"]
    missing = out["y"].isna()
    if zeros_as_missing:
        missing |= out["y"].eq(0)
    out["is_imputed"] = missing
    out.loc[missing, "y"] = np.nan

    filled = []
    for _, g in out.groupby("atm_id", sort=False):
        y = g["y"].to_numpy(copy=True)
        obs = ~np.isnan(y)  # observed (non-imputed) flags, fixed before filling
        for t in np.where(~obs)[0]:
            same_wd = [t - 7 * k for k in range(1, max_lookback_weeks + 1) if t - 7 * k >= 0]
            cand = [y[s] for s in same_wd if obs[s]]
            if not cand:
                past = y[max(0, t - 28):t][obs[max(0, t - 28):t]]
                cand = list(past)
            y[t] = np.median(cand) if cand else np.nan
        filled.append(y)
    out["y"] = np.concatenate(filled)
    return out


def summarise(df: pd.DataFrame) -> dict:
    """Facts reported in M0 (computed, not typed by hand)."""
    y = df["y_raw"] if "y_raw" in df else df["y"]
    per = df.groupby("atm_id")["y"].agg(["mean", "std"])
    return {
        "n_series": df["atm_id"].nunique(),
        "start": str(df["date"].min().date()),
        "end": str(df["date"].max().date()),
        "n_days": df["date"].nunique(),
        "missing_rate": float(y.isna().mean()),
        "n_zeros": int(y.eq(0).sum()),
        "mean": float(y.mean()),
        "max": float(y.max()),
        "series_mean_q": per["mean"].quantile([0, 0.25, 0.5, 0.75, 1]).round(2).tolist(),
        "series_cv_q": (per["std"] / per["mean"]).quantile([0, 0.25, 0.5, 0.75, 1]).round(2).tolist(),
    }
