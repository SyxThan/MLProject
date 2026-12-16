"""Shared loaders for the dashboard. Reads ONLY exported artifacts (no training)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.config import load_config  # noqa: E402

ART = ROOT / "artifacts"
TAB = ROOT / "reports" / "tables"
FIG = ROOT / "reports" / "figures"

POLICY_LABEL = {"P1": "P1 · chia đều, định kỳ", "P2": "P2 · TB lịch sử + ROP",
                "P3": "P3 · XGBoost P50 + ROP", "P4": "P4 · XGBoost + MILP (đề xuất)",
                "Pstar": "P* · thông tin hoàn hảo",
                "P2d": "P2d · TB lịch sử + ROP mặc định (z = 1.645)", "P3d": "P3d · XGBoost P50 + ROP mặc định"}
POLICY_COLOR = {"P1": "#9e9e9e", "P2": "#5b8bd0", "P3": "#e0a030", "P4": "#2e9a5a", "Pstar": "#7b4fa0",
                "P2d": "#a9c1e8", "P3d": "#f0cf8f"}
SIM_NOTE = ("Dữ liệu vận hành (sức chứa, tồn quỹ, chi phí) là **mô phỏng**; nhu cầu lấy từ NN5 (ATM Anh 1996–98) "
            "× scale_factor, đơn vị *triệu VND mô phỏng*. Không phải dữ liệu ngân hàng thật.")


@st.cache_data
def cfg() -> dict:
    return load_config()


def need(path: Path) -> Path:
    if not path.exists():
        st.error(f"Thiếu artifact `{path.relative_to(ROOT)}`. Chạy notebook tương ứng trên Kaggle và tải output về `artifacts/`.")
        st.stop()
    return path


@st.cache_data
def table(name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(need(TAB / name), **kw)


@st.cache_data
def parquet(name: str) -> pd.DataFrame:
    return pd.read_parquet(need(ART / name))


@st.cache_data
def sim_logs() -> pd.DataFrame:
    return parquet("simulation_logs_S1_seed42.parquet")


@st.cache_data
def ops(seed: int = 42) -> pd.DataFrame:
    o = pd.read_csv(need(ART / "operations_simulated.csv"))
    return o[o["seed"] == seed].reset_index(drop=True)


@st.cache_data
def sim_results() -> pd.DataFrame:
    parts = [ART / "simulation_results_main.parquet", ART / "simulation_results_analysis.parquet"]
    found = [pd.read_parquet(p) for p in parts if p.exists()]
    if not found:
        need(parts[0])
    return pd.concat(found, ignore_index=True)


@st.cache_data
def demand_history() -> pd.DataFrame:
    """Actual (imputed) demand in simulated mVND for the network ATMs."""
    df = parquet("nn5_clean.parquet")
    net = pd.read_csv(need(ART / "network_atms.csv"))["atm_id"].tolist()
    sf = cfg()["units"]["scale_factor"]
    d = df[df["atm_id"].isin(net)][["atm_id", "date", "y", "is_imputed"]].copy()
    d["demand_mvnd"] = d["y"] * sf
    return d


@st.cache_data
def holdout_forecasts() -> pd.DataFrame:
    f = parquet("forecasts_holdout.parquet")
    sf = cfg()["units"]["scale_factor"]
    f = f[f["is_network"]].copy()
    for c in ["mean", "p50", "p80", "p90", "y_target"]:
        f[c] = f[c] * sf
    return f


@st.cache_data
def residual_blocks_xgb() -> np.ndarray:
    from src.simulation.demand_paths import residual_blocks
    return residual_blocks(parquet("forecasts_backtest_daily.parquet"), "xgboost")


def risk_level(days: float) -> str:
    return "🔴 Cao" if days < 1 else ("🟠 Trung bình" if days < 2 else "🟢 Thấp")


def days_to_stockout(cash: np.ndarray, point: np.ndarray) -> np.ndarray:
    """cash (N,), point forecasts (N, 7) -> fractional days until cumulative demand > cash."""
    cum = np.cumsum(point, axis=1)
    out = np.full(len(cash), 7.0)
    for i in range(len(cash)):
        k = np.searchsorted(cum[i], cash[i], side="right")
        if k < 7:
            prev = cum[i, k - 1] if k > 0 else 0.0
            out[i] = k + (cash[i] - prev) / max(point[i, k], 1e-9)
    return out
