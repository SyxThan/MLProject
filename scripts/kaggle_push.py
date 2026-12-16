"""Automate the Kaggle side: private datasets, notebook push (= "Save & Run All" -> new
version), status polling and output download. Uses the official Kaggle CLI.

Prerequisite (once): put your Kaggle API token in ~/.kaggle/kaggle.json
(Kaggle -> Settings -> API -> Create New Token). Internet-enabled notebooks (04a/04b)
need a phone-verified Kaggle account.

  python scripts/kaggle_push.py whoami
  python scripts/kaggle_push.py datasets                # create or new version of both datasets
  python scripts/kaggle_push.py push 01 02 03           # push notebooks (runs them on Kaggle)
  python scripts/kaggle_push.py wait 03                 # block until finished (exit 1 on error)
  python scripts/kaggle_push.py status                  # status of every notebook
  python scripts/kaggle_push.py pull 03 03b 04a 04b     # download outputs into artifacts/ + reports/
  python scripts/kaggle_push.py all                     # datasets + all waves + pull
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "kaggle_build"
RAW = "nn5_daily_dataset_with_missing_values.ts"

DATASETS = {
    "nn5": {"slug": "nn5-daily-atm", "title": "NN5 Daily ATM Withdrawals with Missing"},
    "code": {"slug": "atm-cash-code", "title": "ATM Cash Management Project Code"},
}
# key: (slug, title, notebook file, gpu, internet, kernel sources)
NOTEBOOKS = {
    "01": ("atm-01-data-eda", "ATM 01 Data EDA", "01_data_eda.ipynb", False, True, []),
    "02": ("atm-02-features-backtest", "ATM 02 Features Backtest", "02_features_backtest.ipynb", False, True, []),
    "03": ("atm-03-models-tuning", "ATM 03 Models Tuning", "03_models_tuning_quantile.ipynb", False, True, []),
    "03b": ("atm-03b-deep-learning", "ATM 03b Deep Learning", "03b_deep_learning.ipynb", True, True, ["03"]),
    "03c": ("atm-03c-model-assessment", "ATM 03c Model Assessment", "03c_model_assessment.ipynb", False, True, ["03"]),
    "03d": ("atm-03d-spike-classification", "ATM 03d Spike Classification", "03d_spike_classification.ipynb",
            False, True, []),
    "04a": ("atm-04a-allocation-main", "ATM 04a Allocation Main",
            "04a_allocation_main_experiment.ipynb", False, True, ["03"]),
    "04b": ("atm-04b-sensitivity-rq3", "ATM 04b Sensitivity RQ3",
            "04b_sensitivity_tradeoff_rq3.ipynb", False, True, ["03", "03b"]),
}
WAVES = [["01", "02", "03", "03d"], ["03b", "03c", "04a"], ["04b"]]


def kaggle(*args, check=True) -> subprocess.CompletedProcess:
    cmd = [sys.executable, "-m", "kaggle", *args]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"kaggle {' '.join(args)} failed:\n{r.stdout}\n{r.stderr}")
    return r


def username() -> str:
    """KAGGLE_USERNAME env var, else the authenticated CLI config (token or `kaggle auth login`)."""
    import os
    import re
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"]
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        u = api.get_config_value("username")
        if u:
            return u
    except Exception:
        pass
    out = kaggle("config", "view", check=False).stdout
    m = re.search(r"username:\s*(\S+)", out)
    if not m:
        raise SystemExit("Not signed in to Kaggle: run `kaggle auth login` (or set KAGGLE_USERNAME).")
    return m.group(1)


# ----------------------------------------------------------------------------- datasets
def _stage_dataset(key: str, user: str) -> Path:
    d = BUILD / "datasets" / key
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    meta = DATASETS[key]
    if key == "nn5":
        src = next(p for p in [ROOT / "data" / "raw" / RAW, ROOT.parent / RAW] if p.exists())
        shutil.copy2(src, d / RAW)
        desc = ("NN5 forecasting competition: 111 daily ATM cash-withdrawal series (UK), version WITH "
                "missing values, from the Monash Time Series Forecasting Archive (Zenodo, CC BY 4.0). "
                "Uploaded unchanged for a university ML project.")
    else:
        subprocess.run([sys.executable, str(ROOT / "scripts" / "package_for_kaggle.py")], check=True)
        shutil.copy2(ROOT / "dist" / "atm-code.zip", d / "atm-code.zip")
        desc = "Source code (src/, config/, tests/) used by the ATM cash management notebooks."
    (d / "dataset-metadata.json").write_text(json.dumps({
        "title": meta["title"], "id": f"{user}/{meta['slug']}",
        "licenses": [{"name": "other"}], "description": desc}, indent=2), encoding="utf-8")
    return d


def push_datasets(user: str) -> None:
    for key, meta in DATASETS.items():
        d = _stage_dataset(key, user)
        ref = f"{user}/{meta['slug']}"
        exists = kaggle("datasets", "status", ref, check=False).returncode == 0
        if exists:
            kaggle("datasets", "version", "-p", str(d), "-m", f"update {time.strftime('%Y-%m-%d %H:%M')}",
                   "-r", "skip")
            print(f"dataset {ref}: new version uploaded")
        else:
            kaggle("datasets", "create", "-p", str(d), "-r", "skip")   # private by default
            print(f"dataset {ref}: created (private)")
    for meta in DATASETS.values():          # notebooks must not start before processing ends
        ref = f"{user}/{meta['slug']}"
        for _ in range(60):
            out = kaggle("datasets", "status", ref, check=False).stdout.strip().lower()
            if "ready" in out:
                break
            time.sleep(10)
        print(f"dataset {ref}: {out or 'unknown'}")


# ----------------------------------------------------------------------------- notebooks
def _stage_kernel(key: str, user: str) -> Path:
    slug, title, nb, gpu, internet, sources = NOTEBOOKS[key]
    d = BUILD / "kernels" / key
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    shutil.copy2(ROOT / "notebooks" / "kaggle" / nb, d / nb)
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{user}/{slug}", "title": title, "code_file": nb, "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": gpu, "enable_tpu": False,
        "enable_internet": internet,
        "dataset_sources": [f"{user}/{m['slug']}" for m in DATASETS.values()],
        "competition_sources": [],
        "kernel_sources": [f"{user}/{NOTEBOOKS[s][0]}" for s in sources],
    }, indent=2), encoding="utf-8")
    return d


def push(keys: list[str], user: str) -> None:
    for k in keys:
        d = _stage_kernel(k, user)
        r = kaggle("kernels", "push", "-p", str(d))
        print(f"[{k}] {r.stdout.strip()}")


def status(key: str, user: str) -> str:
    r = kaggle("kernels", "status", f"{user}/{NOTEBOOKS[key][0]}", check=False)
    txt = (r.stdout + r.stderr).strip()
    for s in ("complete", "error", "cancel", "running", "queued"):
        if s in txt.lower():
            return s
    return txt or "unknown"


def wait(keys: list[str], user: str, poll: int = 60, timeout_h: float = 3.0) -> bool:
    t0 = time.time()
    pending = set(keys)
    ok = True
    while pending and time.time() - t0 < timeout_h * 3600:
        for k in sorted(pending):
            s = status(k, user)
            if s in ("complete", "error", "cancel"):
                print(f"[{k}] {s} after {(time.time() - t0) / 60:.0f} min", flush=True)
                pending.discard(k)
                ok &= s == "complete"
        if pending:
            time.sleep(poll)
    if pending:
        print("timeout waiting for", pending)
        return False
    return ok


def pull(keys: list[str], user: str) -> None:
    for k in keys:
        out = BUILD / "outputs" / k
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        kaggle("kernels", "output", f"{user}/{NOTEBOOKS[k][0]}", "-p", str(out))
        n = 0
        for f in out.rglob("*"):
            if not f.is_file():
                continue
            if f.parent.name in ("figures", "tables"):
                dst = ROOT / "reports" / f.parent.name / f.name
            elif f.suffix in (".parquet", ".csv", ".pkl", ".pt") and f.parent == out:
                dst = ROOT / "artifacts" / f.name
            elif f.suffix == ".ipynb":
                dst = ROOT / "notebooks" / "kaggle_executed" / f.name
            else:
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst)
            n += 1
        print(f"[{k}] pulled {n} files")


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 0
    cmd, keys = argv[0], argv[1:] or list(NOTEBOOKS)
    user = username()
    if cmd == "whoami":
        print(user)
    elif cmd == "datasets":
        push_datasets(user)
    elif cmd == "push":
        push(keys, user)
    elif cmd == "status":
        for k in keys:
            print(k, NOTEBOOKS[k][0], status(k, user))
    elif cmd == "wait":
        return 0 if wait(keys, user) else 1
    elif cmd == "pull":
        pull(keys, user)
    elif cmd == "all":
        push_datasets(user)
        for wave in WAVES:
            push(wave, user)
            if not wait(wave, user):
                print("a notebook failed -> stopping; check it on Kaggle")
                return 1
        pull(list(NOTEBOOKS), user)
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
