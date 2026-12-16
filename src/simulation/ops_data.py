"""Simulated operational data (NOT real bank data). Deterministic given `seed`."""
from __future__ import annotations

import numpy as np
import pandas as pd


def generate_ops(network: pd.DataFrame, cfg: dict, seed: int) -> pd.DataFrame:
    """network: atm_id + `mean` (train-period mean daily demand in NN5 units).
    Returns one row per ATM, all money in simulated million VND (mVND)."""
    o, c = cfg["operations_simulated"], cfg["costs_simulated"]
    sf = cfg["units"]["scale_factor"]
    rng = np.random.default_rng(seed)
    n = len(network)
    mean_mvnd = network["mean"].to_numpy() * sf
    K = mean_mvnd * rng.uniform(*o["capacity_days"], n)
    K = np.clip(np.round(K / 50) * 50, o["capacity_min"], o["capacity_max"])
    I0 = np.round(K * rng.uniform(*o["initial_fill_ratio"], n), 1)
    tau = np.round(rng.uniform(*o["service_time_hours"], n), 2)
    return pd.DataFrame({
        "atm_id": network["atm_id"].to_numpy(),
        "mean_demand_mvnd_simulated": mean_mvnd.round(1),
        "capacity_mvnd_simulated": K,
        "initial_cash_mvnd_simulated": I0,
        "service_time_h_simulated": tau,
        "holding_cost_simulated": c["holding_per_mvnd_day"],
        "shortage_cost_simulated": c["shortage_per_mvnd"],
        "fixed_cost_simulated": c["fixed_per_visit"],
        "seed": seed,
    })


def daily_budget(network: pd.DataFrame, cfg: dict, ratio_multiplier: float = 1.0) -> float:
    """B_t = budget_ratio x mean daily network demand over the train period (mVND)."""
    sf = cfg["units"]["scale_factor"]
    return float(cfg["optimization"]["budget_ratio"] * ratio_multiplier * network["mean"].sum() * sf)
