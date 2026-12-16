"""Generalisation checks (notebook 05).

1. Unseen ATMs inside NN5: leave-ATM-out folds. The global model is fitted on the other ATMs
   only; the held-out ATMs contribute nothing to training (their K-Means cluster is assigned
   from their own train-period profile with centroids fitted on the training ATMs).
2. External dataset: daily per-ATM transaction amounts of 2015 (file
   `kaggle_partners_2015_2016.csv`, Russia, values anonymised by a constant factor). Same
   pipeline, own calendar (RU holidays), own time splits.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..data.nn5_loader import impute_past_only


def atm_folds(atm_ids: list[str], n_folds: int, seed: int) -> list[list[str]]:
    """Disjoint ATM groups of (almost) equal size, random but reproducible."""
    rng = np.random.default_rng(seed)
    ids = np.array(sorted(atm_ids))
    rng.shuffle(ids)
    return [sorted(part.tolist()) for part in np.array_split(ids, n_folds)]


def find_external_file(name: str, project_root: Path) -> Path:
    """Local: data/raw or the folder above the repo; Kaggle: any attached input."""
    cands = [project_root / "data" / "raw" / name, project_root.parent / name]
    if Path("/kaggle/input").exists():
        cands += sorted(Path("/kaggle/input").rglob(name))
    for c in cands:
        if Path(c).exists():
            return Path(c)
    raise FileNotFoundError(f"{name} not found in {cands[:2]} (or /kaggle/input)")


def load_external(path: Path, start: str, end: str, min_coverage: float,
                  max_lookback_weeks: int = 4) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Long frame atm_id/date/y on a complete daily grid; days without a record are missing
    (not zero). Keeps ATMs observed on >= min_coverage of the days, then applies the same
    past-only imputation as NN5. Returns (clean long frame, per-ATM coverage table)."""
    raw = pd.read_csv(path, parse_dates=["trxn_date"])
    dates = pd.date_range(start, end, freq="D")
    raw = raw[raw["trxn_date"].between(dates[0], dates[-1])]
    w = raw.pivot(index="atm_id", columns="trxn_date", values="trxn_amt_rub").reindex(columns=dates)
    cov = w.notna().mean(axis=1).rename("coverage").reset_index()
    cov["kept"] = cov["coverage"] >= min_coverage
    keep = cov.loc[cov["kept"], "atm_id"]
    w = w.loc[keep]
    w.index = [f"R{int(i)}" for i in w.index]
    long = (w.stack(future_stack=True).rename("y").rename_axis(["atm_id", "date"]).reset_index())
    clean = impute_past_only(long, zeros_as_missing=True, max_lookback_weeks=max_lookback_weeks)
    return clean, cov


def external_cfg(base_cfg: dict, ext: dict) -> dict:
    """Config view for `stage_frames` with the external dataset's own splits."""
    cfg = {k: v for k, v in base_cfg.items()}
    cfg["splits"] = ext["splits"]
    cfg["backtest"] = {**base_cfg["backtest"], "n_origins": ext["n_origins"]}
    return cfg
