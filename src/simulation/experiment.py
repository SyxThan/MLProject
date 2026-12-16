"""Experiment wiring: scenarios, forecast sources, policies, seeds -> KPI tables."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .demand_paths import planning_inputs, point_matrix, residual_blocks
from .ops_data import daily_budget, generate_ops
from .simulator import SimSetup, simulate

POLICY_IMPL = {  # policy code -> (simulator policy, forecast source key in config)
    "P1": "periodic", "P2": "rop", "P3": "rop", "P4": "milp", "Pstar": "milp",
    "P2d": "rop", "P3d": "rop",       # untuned textbook ROP (reference arms)
}


def sim_dates(cfg: dict) -> pd.DatetimeIndex:
    s = cfg["splits"]["simulation_holdout"]
    return pd.date_range(s["start"], s["end"], freq="D")


def actual_matrix(df: pd.DataFrame, atm_ids: list[str], dates: pd.DatetimeIndex, sf: float) -> np.ndarray:
    w = df.pivot(index="atm_id", columns="date", values="y").loc[atm_ids, dates]
    return w.to_numpy(float) * sf


def apply_demand_scenario(df: pd.DataFrame, sc: dict, atm_ids: list[str],
                          dates: pd.DatetimeIndex, seed: int) -> tuple[pd.DataFrame, dict]:
    """Returns modified long data (history before the holdout untouched) + description."""
    out = df.copy()
    in_sim = out["date"].isin(dates)
    info = {}
    if "demand_multiplier" in sc:
        out.loc[in_sim, "y"] *= sc["demand_multiplier"]
    if "spike_multiplier" in sc:
        rng = np.random.default_rng(seed)
        k = max(1, int(round(sc["spike_atm_fraction"] * len(atm_ids))))
        atms = rng.choice(atm_ids, size=k, replace=False)
        for a in atms:
            start = dates[rng.integers(0, len(dates) - sc["spike_days"])]
            days = pd.date_range(start, periods=sc["spike_days"])
            m = out["atm_id"].eq(a) & out["date"].isin(days)
            out.loc[m, "y"] *= sc["spike_multiplier"]
            info[a] = str(start.date())
    return out, info


def oracle_point(df: pd.DataFrame, atm_ids, origins: pd.DatetimeIndex, sf: float) -> np.ndarray:
    """Perfect foresight y[origin+h]; beyond the data end fall back to y[target-7]."""
    w = df.pivot(index="atm_id", columns="date", values="y").loc[atm_ids]
    last = w.columns.max()
    out = np.zeros((len(origins), len(atm_ids), 7))
    for o, od in enumerate(origins):
        for h in range(1, 8):
            t = od + pd.Timedelta(days=h)
            while t > last:
                t -= pd.Timedelta(days=7)
            out[o, :, h - 1] = w[t].to_numpy()
    return out * sf


def build_plans(fc_hold: pd.DataFrame, blocks: dict, df_actual: pd.DataFrame, atm_ids, origins,
                sources: list[str], q: float, cfg: dict, levels: pd.Series | None = None,
                residual_source: str | None = None) -> dict:
    """Planning inputs per forecast source (common random numbers: fixed sampling seed).
    levels (NN5 units, atm -> train mean) switches to the additive residual model.
    residual_source: use THIS model's residual blocks for every source (RQ3 'shared' arm),
    so that sources differ only in their point forecasts."""
    sf = cfg["units"]["scale_factor"]
    oc = cfg["optimization"]
    lv = None if levels is None else levels.reindex(atm_ids).to_numpy() * sf
    plans = {}
    for src in sources:
        if src == "oracle":
            pt = oracle_point(df_actual, atm_ids, origins, sf)
            plans[src] = planning_inputs(pt, None, q, 0, cfg["seed"])
        else:
            pt = point_matrix(fc_hold, src, atm_ids, origins, sf)
            blk = blocks[residual_source or src]
            plans[src] = planning_inputs(pt, blk, q, oc["n_demand_scenarios"], cfg["seed"], level=lv)
    return plans


def make_setup(cfg: dict, ops: pd.DataFrame, network: pd.DataFrame, actual: np.ndarray,
               plan: dict, origins, scenario: dict, overrides: dict | None = None) -> SimSetup:
    o, c, oc = cfg["operations_simulated"], cfg["costs_simulated"], cfg["optimization"]
    ov = overrides or {}
    return SimSetup(
        atm_ids=list(ops["atm_id"]), dates=sim_dates(cfg), actual=actual, plan=plan,
        plan_origins=origins,
        K=ops["capacity_mvnd_simulated"].to_numpy(float),
        I0=ops["initial_cash_mvnd_simulated"].to_numpy(float),
        tau=ops["service_time_h_simulated"].to_numpy(float),
        p=ov.get("p", c["shortage_per_mvnd"]), h=ov.get("h", c["holding_per_mvnd_day"]),
        f=ov.get("f", c["fixed_per_visit"]),
        B=daily_budget(network, cfg, scenario.get("budget_ratio_multiplier", 1.0)),
        L=scenario.get("lead_time_days", o["lead_time_days"]),
        H=o["service_hours_per_day"],
        v_max=scenario.get("max_visits_per_day", o["max_visits_per_day"]),
        T=oc["milp_horizon_days"],
        solver={"name": oc["solver"], "time_limit": oc["time_limit_sec"], "gap": oc["mip_gap"],
                "overflow_pen": oc["overflow_penalty"]},
    )


def run_policy(setup: SimSetup, policy: str, cfg: dict) -> tuple[pd.DataFrame, dict]:
    pc = cfg["policies"]
    impl = POLICY_IMPL[policy]
    if impl == "periodic":
        return simulate(setup, "periodic", period=pc["P1"]["period_days"])
    if impl == "rop":
        return simulate(setup, "rop", z=pc[policy]["service_level_z"],
                        cover_days=pc[policy].get("cover_days", pc["rop_cover_days"]))
    return simulate(setup, "milp")


# ------------------------------------------------------------------ policy tuning (no holdout)
def tuning_window(fc_daily: pd.DataFrame, cfg: dict) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """Window used to tune the decision policies = the forecasting TEST period, where
    daily-origin out-of-sample forecasts exist (notebook 03). Simulation days are origin + 1,
    capped at the end of the test split, so the holdout is never touched."""
    fc = fc_daily[fc_daily["model"] == "xgboost"] if "xgboost" in set(fc_daily["model"]) else fc_daily
    o = pd.DatetimeIndex(sorted(pd.to_datetime(fc["origin_date"]).unique()))
    end = pd.Timestamp(cfg["splits"]["test_backtest"]["end"])
    dates = o + pd.Timedelta(days=1)
    dates = dates[dates <= end]
    assert len(dates) == (dates[-1] - dates[0]).days + 1, "tuning days must be contiguous"
    return dates, dates - pd.Timedelta(days=1)


def tuning_cfg(cfg: dict, dates: pd.DatetimeIndex) -> dict:
    import copy
    c = copy.deepcopy(cfg)
    c["splits"]["simulation_holdout"] = {"start": str(dates[0].date()), "end": str(dates[-1].date())}
    return c


def tune_rop(df: pd.DataFrame, fc_daily: pd.DataFrame, blocks: dict, network: pd.DataFrame,
             ops: dict, cfg: dict, levels: pd.Series, seeds: list[int], z_grid, cover_grid,
             policies: dict | None = None, overrides: dict | None = None, n_jobs: int = -1):
    """Grid search of the ROP safety factor z and order-up-to cover (days) for P2 / P3 on the
    tuning window (test period), scenario S1. Returns (all runs, mean table, best params)."""
    import copy
    from joblib import Parallel, delayed
    policies = policies or {"P2": "dow_mean_8w", "P3": "xgboost"}
    dates, origins = tuning_window(fc_daily, cfg)
    ct = tuning_cfg(cfg, dates)
    ids = list(network["atm_id"])
    sf = cfg["units"]["scale_factor"]
    act = actual_matrix(df, ids, dates, sf)
    plans = build_plans(fc_daily, blocks, df, ids, origins, sorted(set(policies.values())),
                        cfg["optimization"]["service_quantile"], ct, levels=levels)
    jobs = []
    for pol, src in policies.items():
        for z in z_grid:
            for cov in cover_grid:
                cj = copy.deepcopy(ct)
                cj["policies"][pol]["service_level_z"] = float(z)
                cj["policies"][pol]["cover_days"] = int(cov)
                for s in seeds:
                    st = make_setup(cj, ops[s], network, act, plans[src], origins, {}, overrides)
                    jobs.append((st, pol, cj, {"exp": "rop_tuning", "seed": s, "z": float(z),
                                               "cover_days": int(cov), "source": src}))
    out = Parallel(n_jobs=n_jobs)(delayed(run_one)(st, p, c, m, False) for st, p, c, m in jobs)
    res = pd.DataFrame([r for r, _ in out])
    tab = (res.groupby(["policy", "z", "cover_days"])
           [["total_cost", "service_level_%", "stockout_atm_days", "avg_idle_cash_network", "visits"]]
           .mean().reset_index())
    best = {pol: tab[tab["policy"] == pol].sort_values("total_cost").iloc[0].to_dict() for pol in policies}
    return res, tab, best


def load_blocks(fc_daily: pd.DataFrame, sources, levels: pd.Series | None = None) -> dict:
    return {s: residual_blocks(fc_daily, s, levels) for s in sources if s != "oracle"}


def train_levels(df: pd.DataFrame, cfg: dict) -> pd.Series:
    """Per-ATM mean demand over the TRAIN split (NN5 units): scale of the additive residuals."""
    tr = df[df["date"] <= pd.Timestamp(cfg["splits"]["train"]["end"])]
    return tr.groupby("atm_id")["y"].mean()


# ------------------------------------------------------------------ scenario forecasts
def scenario_forecasts(df_mod: pd.DataFrame, cal: pd.DataFrame, clusters: pd.DataFrame,
                       models: dict, cfg: dict, origins: pd.DatetimeIndex) -> pd.DataFrame:
    """Re-run the frozen M3 holdout models on a modified history (S2 / S3): forecasts react
    to the new demand only through past data, exactly as in production."""
    from ..forecasting.backtest import Panel
    from ..forecasting.models import add_static, dow_mean, seasonal_naive, to_long
    panel = Panel.from_long(df_mod, cal)
    o_idx = np.array([panel.dates.get_loc(o) for o in origins])
    X = add_static(panel.features(o_idx), clusters, panel.atm_ids)
    out = [to_long(X, "seasonal_naive", seasonal_naive(X)),
           to_long(X, "dow_mean_8w", dow_mean(X, cfg["forecasting"]["dow_mean_weeks"]))]
    for name in ("ridge", "xgboost"):
        if name in models:
            out.append(to_long(X, name, models[name].predict(X)))
    return pd.concat(out, ignore_index=True)


# ------------------------------------------------------------------ parallel runner
def run_one(setup: SimSetup, policy: str, cfg: dict, meta: dict, keep_log: bool = False):
    import time
    t = time.time()
    log, k = run_policy(setup, policy, cfg)
    row = {**meta, "policy": policy, **k, "run_sec": time.time() - t}
    if keep_log:
        log = log.assign(**{m: v for m, v in meta.items() if isinstance(v, (str, int, float))},
                         policy=policy)
        return row, log
    return row, None


def run_many(jobs: list[tuple], cfg: dict, n_jobs: int = -1):
    """jobs: (setup, policy, meta, keep_log). Returns (kpi DataFrame, list of logs)."""
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=n_jobs, verbose=0)(
        delayed(run_one)(s, p, cfg, m, k) for s, p, m, k in jobs)
    rows = pd.DataFrame([r for r, _ in res])
    logs = [l for _, l in res if l is not None]
    return rows, logs


def summarise(res: pd.DataFrame, by: list[str], metrics: list[str]) -> pd.DataFrame:
    g = res.groupby(by)[metrics]
    m, s = g.mean(), g.std()
    out = m.copy()
    for c in metrics:
        out[c] = m[c].map("{:.2f}".format) + " ± " + s[c].fillna(0).map("{:.2f}".format)
    return out
