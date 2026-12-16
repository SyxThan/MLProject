"""Split assignment, calendar features (GB holidays) and network ATM selection."""
from __future__ import annotations

import holidays
import numpy as np
import pandas as pd


def assign_split(dates: pd.Series, splits: dict) -> pd.Series:
    out = pd.Series(pd.NA, index=dates.index, dtype="object")
    for name, s in splits.items():
        mask = dates.between(pd.Timestamp(s["start"]), pd.Timestamp(s["end"]))
        out[mask] = name
    if out.isna().any():
        raise ValueError("Some dates fall outside every split")
    return out


def gb_holidays(start: str, end: str, country: str = "GB", subdiv: str | None = "ENG") -> pd.DatetimeIndex:
    years = range(pd.Timestamp(start).year, pd.Timestamp(end).year + 2)
    # default: England & Wales bank holidays (NN5 = UK ATMs); other countries for the
    # external-dataset generalisation check (notebook 05)
    hd = holidays.country_holidays(country, subdiv=subdiv, years=years)
    return pd.DatetimeIndex(sorted(pd.Timestamp(d) for d in hd.keys()))


def calendar_frame(start: str, end: str, country: str = "GB",
                   subdiv: str | None = "ENG") -> pd.DataFrame:
    """Calendar features that are known in advance (safe for any target date).
    The column keeps the name `is_holiday_gb` for every country so that a model trained on
    NN5 can be applied unchanged; it always means "public holiday of the data's country"."""
    dates = pd.date_range(start, end, freq="D")
    hol = gb_holidays(start, end, country, subdiv)
    hol_arr = hol.values.astype("datetime64[D]").astype(np.int64)
    d_arr = dates.values.astype("datetime64[D]").astype(np.int64)
    idx = np.searchsorted(hol_arr, d_arr)
    nxt = hol_arr[np.clip(idx, 0, len(hol_arr) - 1)]
    prv = hol_arr[np.clip(np.searchsorted(hol_arr, d_arr, side="right") - 1, 0, len(hol_arr) - 1)]
    cal = pd.DataFrame({
        "date": dates,
        "day_of_week": dates.dayofweek,
        "day_of_month": dates.day,
        "month": dates.month,
        "is_weekend": (dates.dayofweek >= 5).astype(int),
        "is_holiday_gb": dates.isin(hol).astype(int),
        "days_to_holiday": np.clip(nxt - d_arr, 0, 30),
        "days_from_holiday": np.clip(d_arr - prv, 0, 30),
    })
    # Christmas season (EDA: largest calendar effect in NN5, multi-day)
    day = dates.values.astype("datetime64[D]")
    xmas_this = pd.to_datetime(dict(year=dates.year, month=12, day=25)).values.astype("datetime64[D]")
    xmas_prev = pd.to_datetime(dict(year=dates.year - 1, month=12, day=25)).values.astype("datetime64[D]")
    to_x = (xmas_this - day).astype(int)
    since = np.where(to_x <= 0, -to_x, (day - xmas_prev).astype(int))
    cal["days_to_christmas"] = np.where(to_x >= 0, np.clip(to_x, 0, 30), 30)
    cal["days_since_christmas"] = np.clip(since, 0, 30)
    return cal


def select_network(df: pd.DataFrame, n_atm: int, train_end: str, seed: int) -> pd.DataFrame:
    """Stratified by coefficient of variation (computed on TRAIN only) into 4 quartiles."""
    tr = df[df["date"] <= pd.Timestamp(train_end)]
    stats = tr.groupby("atm_id")["y"].agg(mean="mean", std="std").reset_index()
    stats["cv"] = stats["std"] / stats["mean"]
    stats["cv_quartile"] = pd.qcut(stats["cv"], 4, labels=[1, 2, 3, 4]).astype(int)
    rng = np.random.default_rng(seed)
    per_q = n_atm // 4
    extra = n_atm - per_q * 4
    picks = []
    for q in range(1, 5):
        pool = stats[stats["cv_quartile"] == q]["atm_id"].to_numpy()
        k = per_q + (1 if q <= extra else 0)
        picks.extend(rng.choice(np.sort(pool), size=k, replace=False))
    net = stats[stats["atm_id"].isin(picks)].copy()
    return net.sort_values(["cv_quartile", "cv"]).reset_index(drop=True)
