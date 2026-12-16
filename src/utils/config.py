"""Config loading and environment-aware paths (Kaggle vs local)."""
from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ON_KAGGLE = Path("/kaggle/working").exists()


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else PROJECT_ROOT / "config" / "simulation.yaml"
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@dataclass(frozen=True)
class Paths:
    raw_file: Path
    out: Path          # artifacts root (/kaggle/working on Kaggle)
    figures: Path
    tables: Path


def get_paths(cfg: dict) -> Paths:
    d = cfg["data"]
    if ON_KAGGLE:
        # search every attached dataset for the raw file (slug may differ)
        hits = list(Path("/kaggle/input").rglob(d["raw_file"]))
        if not hits:
            raise FileNotFoundError(f"{d['raw_file']} not found under /kaggle/input")
        raw = hits[0]
        out = Path("/kaggle/working")
        figures, tables = out / "figures", out / "tables"
    else:
        candidates = [PROJECT_ROOT / d["local_raw_dir"] / d["raw_file"],
                      PROJECT_ROOT.parent / d["raw_file"]]
        raw = next((c for c in candidates if c.exists()), candidates[0])
        out = PROJECT_ROOT / "artifacts"
        figures, tables = PROJECT_ROOT / "reports" / "figures", PROJECT_ROOT / "reports" / "tables"
    if os.environ.get("ATM_SMOKE"):          # smoke runs never overwrite real results
        out = out / "_smoke"
        figures, tables = out / "figures", out / "tables"
    for p in (out, figures, tables):
        p.mkdir(parents=True, exist_ok=True)
    return Paths(raw, out, figures, tables)


def find_artifact(paths: Paths, name: str) -> Path:
    """Look in this run's output dir first, then (Kaggle) in attached inputs, e.g. the
    output of notebook 03 added as an input dataset."""
    p = paths.out / name
    if p.exists():
        return p
    if os.environ.get("ATM_SMOKE") and (paths.out.parent / name).exists():
        return paths.out.parent / name        # smoke run may read real upstream artifacts
    if ON_KAGGLE:
        hits = sorted(Path("/kaggle/input").rglob(name))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"{name}: run notebook 03 first (or attach its output)")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
