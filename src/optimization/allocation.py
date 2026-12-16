"""Module 2 — single-period, budget-constrained cash allocation (PuLP + CBC).

    min  sum_i p_i u_i + h_i I_end_i + f_i y_i
    s.t. I_end_i = I_i + x_i - D_i + u_i          (balance; u = unmet demand)
         0 <= u_i <= D_i,  I_end_i >= 0
         I_i + x_i <= K_i
         x_i <= M_i y_i,  M_i = K_i - I_i,  y_i in {0,1}
         budget_mode = new_cash     : sum_i x_i         <= B
         budget_mode = network_cash : sum_i (I_i + x_i) <= B
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pulp


def _solver(time_limit: float, gap: float):
    return pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit, gapRel=gap)


def solve_allocation(atm_ids, I, K, D, p, h, f, B: float, budget_mode: str = "new_cash",
                     time_limit: float = 30, gap: float = 1e-4) -> tuple[pd.DataFrame, dict]:
    n = len(atm_ids)
    I, K, D = (np.asarray(a, float) for a in (I, K, D))
    p, h, f = (np.broadcast_to(np.asarray(a, float), (n,)) for a in (p, h, f))
    if np.any(I > K + 1e-9):
        raise ValueError("initial cash exceeds capacity")
    M = K - I

    def build(B_, fixed_y=None):
        m = pulp.LpProblem("allocation", pulp.LpMinimize)
        x = [pulp.LpVariable(f"x_{i}", 0) for i in range(n)]
        u = [pulp.LpVariable(f"u_{i}", 0, D[i]) for i in range(n)]
        e = [pulp.LpVariable(f"Iend_{i}", 0) for i in range(n)]
        if fixed_y is None:
            y = [pulp.LpVariable(f"y_{i}", cat="Binary") for i in range(n)]
        else:
            y = [float(v) for v in fixed_y]
        m += pulp.lpSum(p[i] * u[i] + h[i] * e[i] + f[i] * y[i] for i in range(n))
        bal = {}
        for i in range(n):
            bal[i] = (e[i] == I[i] + x[i] - D[i] + u[i])
            m += bal[i], f"balance_{i}"
            m += I[i] + x[i] <= K[i], f"capacity_{i}"
            m += x[i] <= M[i] * y[i], f"link_{i}"
        if budget_mode == "new_cash":
            m += pulp.lpSum(x) <= B_, "budget"
        elif budget_mode == "network_cash":
            m += pulp.lpSum(I[i] + x[i] for i in range(n)) <= max(B_, float(I.sum())), "budget"
        else:
            raise ValueError(budget_mode)
        return m, x, u, e, y

    m, x, u, e, y = build(B)
    m.solve(_solver(time_limit, gap))
    status = pulp.LpStatus[m.status]
    xv = np.array([v.value() or 0.0 for v in x])
    yv = np.array([round(v.value() or 0.0) for v in y])
    uv = np.array([v.value() or 0.0 for v in u])
    ev = np.array([v.value() or 0.0 for v in e])

    # balance duals: LP with y fixed at the MILP solution (marginal cost of +1 mVND demand)
    lp, *_ = build(B, fixed_y=yv)
    lp.solve(_solver(time_limit, 1e-9))
    bal_dual = np.array([lp.constraints[f"balance_{i}"].pi or 0.0 for i in range(n)])
    # budget "shadow price": finite difference of the MILP optimum (an LP dual with y fixed
    # is 0 whenever the extra cash could only reach ATMs that are already chosen)
    delta = max(100.0, 0.01 * B)     # must be able to pay for a visit (f) to be informative
    m2, *_ = build(B + delta)
    m2.solve(_solver(time_limit, gap))
    budget_marginal = (pulp.value(m2.objective) - pulp.value(m.objective)) / delta

    shortfall_if_none = np.clip(D - I, 0, None)
    out = pd.DataFrame({
        "atm_id": list(atm_ids), "cash_before": I, "capacity": K, "demand_used": D,
        "load_amount": np.round(xv, 3), "replenish": yv.astype(bool),
        "unmet_expected": np.round(uv, 3), "cash_end_expected": np.round(ev, 3),
        "shortfall_if_no_load": shortfall_if_none, "balance_shadow_price": bal_dual,
    })
    # priority: largest expected shortfall without a load first, then fewest days of cover
    cover = np.where(D > 0, I / np.maximum(D, 1e-9), np.inf)
    out["days_of_cover"] = np.round(cover, 2)
    order = out.sort_values(["shortfall_if_no_load", "days_of_cover"], ascending=[False, True]).index
    out.loc[order, "priority"] = np.arange(1, n + 1)
    out["priority"] = out["priority"].astype(int)
    info = {"status": status, "objective": pulp.value(m.objective), "budget": B,
            "budget_mode": budget_mode, "budget_used": float(xv.sum()),
            "budget_marginal_value": budget_marginal, "n_replenish": int(yv.sum())}
    return out, info


def check_solution(sol: pd.DataFrame, B: float, budget_mode: str, tol: float = 1e-5) -> list[str]:
    """Returns a list of violated constraints (empty == feasible)."""
    v = []
    I, x, K, D = sol["cash_before"], sol["load_amount"], sol["capacity"], sol["demand_used"]
    u, e, y = sol["unmet_expected"], sol["cash_end_expected"], sol["replenish"]
    if ((e - (I + x - D + u)).abs() > 1e-2).any(): v.append("balance")
    if (e < -tol).any(): v.append("I_end>=0")
    if ((u < -tol) | (u > D + tol)).any(): v.append("0<=u<=D")
    if (I + x > K + 1e-2).any(): v.append("capacity")
    if ((x > tol) & ~y).any(): v.append("x<=M*y")
    total = x.sum() if budget_mode == "new_cash" else (I + x).sum()
    lim = B if budget_mode == "new_cash" else max(B, I.sum())
    if total > lim + 1e-2: v.append("budget")
    return v
