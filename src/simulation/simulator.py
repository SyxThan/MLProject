"""Sequential operational simulation on simulation_holdout.

Day d (0..nd-1):
  start of day : orders placed at end of day d-L arrive and are loaded (excess over K returned)
  during day   : real demand (NN5, scaled) is served; unmet demand is lost (stockout)
  end of day   : holding cost on remaining cash; the policy sees ONLY the forecast made at
                 origin = this day (data <= d) and current state, and places orders that
                 arrive at the start of day d+L.
The first decision is taken at the end of the day before the holdout (origin = backtest end).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..optimization.milp import solve_multiperiod

EPS = 1e-6


@dataclass
class SimSetup:
    atm_ids: list[str]
    dates: pd.DatetimeIndex              # simulation days
    actual: np.ndarray                   # (N, nd) real demand, mVND
    plan: dict                           # planning inputs: arrays (nd, N, 7) indexed by origin
    plan_origins: pd.DatetimeIndex       # origin date of plan[o]; must equal day o-1
    K: np.ndarray
    I0: np.ndarray
    tau: np.ndarray
    p: float
    h: float
    f: float
    B: float
    L: int = 1
    H: float | None = 8.0
    v_max: int | None = None
    T: int = 7
    solver: dict = field(default_factory=dict)  # name, time_limit, gap, overflow_pen


# ------------------------------------------------------------------ constraint helper
def apply_limits(r: np.ndarray, urgency: np.ndarray, s: SimSetup) -> np.ndarray:
    """Greedy: serve the most urgent orders first within budget, crew hours and V_max."""
    out = np.zeros_like(r)
    budget, hours, visits = s.B, (s.H if s.H is not None else np.inf), 0
    for i in np.argsort(urgency):
        if r[i] <= EPS:
            continue
        if s.v_max is not None and visits >= s.v_max:
            break
        if s.tau[i] > hours + EPS or budget <= EPS:
            continue
        q = min(r[i], budget)
        out[i] = q
        budget -= q
        hours -= s.tau[i]
        visits += 1
    return out


# ------------------------------------------------------------------ policies
def policy_periodic(s: SimSetup, d: int, o: int, I: np.ndarray, A: np.ndarray, period: int) -> np.ndarray:
    """P1: rotating groups; each visited ATM gets an equal share of the daily budget."""
    n = len(I)
    group = np.array([(i + d + 1) % period == 0 for i in range(n)])
    if not group.any():
        return np.zeros(n)
    room = np.clip(s.K - I - A[:, :s.L].sum(axis=1), 0, None)
    r = np.where(group, np.minimum(s.B / group.sum(), room), 0.0)
    urgency = I / np.maximum(s.K, 1)
    return apply_limits(r, urgency, s)


def policy_rop(s: SimSetup, d: int, o: int, I: np.ndarray, A: np.ndarray, z: float,
               cover_days: int) -> np.ndarray:
    """P2/P3: reorder point on inventory position, order-up-to S <= K."""
    mu, sd, pt = s.plan["mu_cum"][o], s.plan["sd_cum"][o], s.plan["point"][o]
    L, T = s.L, s.T
    IP = I + A.sum(axis=1)
    rop = mu[:, L] + z * sd[:, L]                     # protect days 1..L+1
    j = min(L + cover_days, T) - 1
    S = mu[:, j] + z * sd[:, j]
    before = mu[:, L - 2] if L >= 2 else 0.0          # demand served before our arrival
    onhand_at_arrival = np.clip(I + A[:, :L].sum(axis=1) - before, 0, None)
    cap = np.clip(s.K - onhand_at_arrival, 0, None)
    q = np.where(IP < rop, np.minimum(np.clip(S - IP, 0, None), cap), 0.0)
    urgency = (IP - mu[:, L]) / np.maximum(pt[:, 0], 1)
    return apply_limits(q, urgency, s)


def policy_milp(s: SimSetup, d: int, o: int, I: np.ndarray, A: np.ndarray, log: list) -> np.ndarray:
    """P4 / P*: rolling-horizon MILP on planning demand D_eff (cumulative-quantile increments)."""
    sv = s.solver
    res = solve_multiperiod(I, s.K, s.plan["D_eff"][o], A, s.L, s.p, s.h, s.f, s.B, s.tau, s.H,
                            s.v_max, sv.get("time_limit", 5), sv.get("gap", 0.02),
                            sv.get("overflow_pen", 1e-3), sv.get("name", "HiGHS"))
    log.append({k: res[k] for k in ("status", "objective", "solve_sec", "gap", "time_limit_hit")})
    r = res["r"]
    # numerical safety: re-apply hard limits (no-op when the MILP is feasible)
    return apply_limits(r, -r, s)


# ------------------------------------------------------------------ simulator
def simulate(s: SimSetup, policy: str, **kw) -> tuple[pd.DataFrame, dict]:
    N, nd = s.actual.shape
    assert s.plan["D_eff"].shape[:2] == (nd, N)
    I = s.I0.astype(float).copy()
    pipe = np.zeros((N, nd + s.T + s.L + 2))
    rows, solver_log = [], []
    orders_placed = np.zeros(nd + 1)
    for d in range(-1, nd):
        if d >= 0:
            arr = pipe[:, d].copy()
            load = np.minimum(arr, s.K - I)
            I += load
            dem = s.actual[:, d]
            served = np.minimum(I, dem)
            unmet = dem - served
            I -= served
            rows.append(pd.DataFrame({
                "date": s.dates[d], "atm_id": s.atm_ids, "arrival": arr, "loaded": load,
                "returned": arr - load, "visit": arr > EPS, "demand": dem, "served": served,
                "unmet": unmet, "cash_end": I.copy()}))
        if d + s.L > nd - 1:                       # orders would arrive after the horizon
            continue
        o = d + 1
        # no-look-ahead guard: the plan used at the end of day d was made at origin = day d
        expected_origin = s.dates[0] - pd.Timedelta(days=1) if d < 0 else s.dates[d]
        assert s.plan_origins[o] == expected_origin, (s.plan_origins[o], expected_origin)
        A = pipe[:, d + 1:d + 1 + s.T]
        if policy == "periodic":
            r = policy_periodic(s, d, o, I, A, kw.get("period", 3))
        elif policy == "rop":
            r = policy_rop(s, d, o, I, A, kw.get("z", 1.645), kw.get("cover_days", 4))
        elif policy == "milp":
            r = policy_milp(s, d, o, I, A, solver_log)
        else:
            raise ValueError(policy)
        assert r.sum() <= s.B + 1e-3 and (r >= -EPS).all()
        if s.v_max is not None:
            assert (r > EPS).sum() <= s.v_max
        pipe[:, d + s.L] += r
        orders_placed[o] = r.sum()
    log = pd.concat(rows, ignore_index=True)
    return log, kpis(log, s, solver_log)


def kpis(log: pd.DataFrame, s: SimSetup, solver_log: list) -> dict:
    D, u = log["demand"].sum(), log["unmet"].sum()
    visits = int(log["visit"].sum())
    hold = s.h * log["cash_end"].sum()
    short = s.p * u
    fixed = s.f * visits
    nd = log["date"].nunique()
    out = {
        "stockout_atm_days": int((log["unmet"] > EPS).sum()),
        "stockout_rate_%": (log["unmet"] > EPS).mean() * 100,
        "unmet_demand": u, "total_demand": D,
        "service_level_%": (1 - u / D) * 100,
        "avg_idle_cash_network": log.groupby("date")["cash_end"].sum().mean(),
        "visits": visits, "returned_cash": log["returned"].sum(),
        "cash_loaded": log["loaded"].sum(),
        "holding_cost": hold, "shortage_cost": short, "fixed_cost": fixed,
        "total_cost": hold + short + fixed, "days": nd,
    }
    if solver_log:
        sl = pd.DataFrame(solver_log)
        out.update({"milp_solves": len(sl), "milp_mean_sec": sl["solve_sec"].mean(),
                    "milp_time_limit_share_%": sl["time_limit_hit"].mean() * 100,
                    "milp_mean_gap_%": sl["gap"].mean() * 100,
                    # solves that did not return a usable solution (orders set to 0): never silent
                    "milp_failed_solves": int((~sl["status"].isin(["Optimal", "Not Solved"])).sum())})
    return out
