"""Time-series cross-validation (expanding window) for model selection.

Each fold k has a validation window [start_k, end_k]. The model is fitted on every
training row whose TARGET date is before start_k (so no target in the window is seen) and
scored on all daily origins whose 7 targets fall inside the window. Only train+validation
data are used: the backtest (test set) and the simulation holdout are never touched.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .backtest import fit_rows
from .metrics import metric_table
from .models import to_long


def cv_splits(frame: pd.DataFrame, folds: list[dict]):
    """Yield (name, train_rows, val_rows) from a daily-origin feature frame (train+val)."""
    for f in folds:
        s, e = pd.Timestamp(f["start"]), pd.Timestamp(f["end"])
        tr = frame[frame["target_date"] < s]
        va = frame[(frame["origin_date"] >= s - pd.Timedelta(days=1)) & (frame["target_date"] <= e)]
        yield f["name"], fit_rows(tr), va


def cv_score(make_model, frame: pd.DataFrame, folds: list[dict], name: str = "m",
             train_eval_rows: int = 20000, seed: int = 42) -> dict:
    """Mean/SD of validation WAPE over folds, plus in-sample (train) WAPE on a subsample
    for over/under-fitting diagnosis."""
    out = {"val": [], "train": [], "sec": 0.0}
    t0 = time.time()
    for fname, tr, va in cv_splits(frame, folds):
        m = make_model().fit(tr)
        out["val"].append(metric_table(to_long(va, name, m.predict(va)))["WAPE"].iloc[0])
        sub = tr.sample(min(train_eval_rows, len(tr)), random_state=seed)
        out["train"].append(metric_table(to_long(sub, name, m.predict(sub)))["WAPE"].iloc[0])
    out["sec"] = time.time() - t0
    return {"cv_wape": float(np.mean(out["val"])), "cv_sd": float(np.std(out["val"])),
            "train_wape": float(np.mean(out["train"])), "sec": round(out["sec"], 1),
            **{f"fold_{i + 1}": v for i, v in enumerate(out["val"])}}


def grid_search(make_model, grid: list[dict], frame: pd.DataFrame, folds: list[dict],
                name: str, verbose: bool = True) -> pd.DataFrame:
    """Evaluate every parameter set by time-series CV; returns a table sorted by cv_wape."""
    rows = []
    for params in grid:
        r = cv_score(lambda: make_model(**params), frame, folds, name)
        rows.append({**params, **r})
        if verbose:
            print(f"  {name} {params} -> CV WAPE {r['cv_wape']:.2f} ± {r['cv_sd']:.2f} "
                  f"(train {r['train_wape']:.2f}, {r['sec']}s)", flush=True)
    return pd.DataFrame(rows).sort_values("cv_wape").reset_index(drop=True)


def random_grid(space: dict, n: int, seed: int = 42) -> list[dict]:
    """Random search: each entry of `space` is a list of candidate values."""
    rng = np.random.default_rng(seed)
    seen, out = set(), []
    for _ in range(n * 20):
        p = {k: v[rng.integers(len(v))] for k, v in space.items()}
        key = tuple(sorted(p.items()))
        if key not in seen:
            seen.add(key)
            out.append({k: (v.item() if hasattr(v, "item") else v) for k, v in p.items()})
        if len(out) == n:
            break
    return out
