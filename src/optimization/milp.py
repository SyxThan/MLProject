"""Module 3 — multi-period replenishment MILP (rolling horizon, explicit lead time).

Decision made at the END of day d. Periods j = 1..T are days d+1..d+T.
Orders placed in period k = 0..T-1 (k = 0 is "now") arrive at the START of period k+L.
Known pipeline A[i, j] (orders placed earlier, not yet arrived) is fixed.

    I_ij = I_i,j-1 + A_ij + R_ij - o_ij - D_ij + u_ij         R_ij = r_i,j-L (0 if j-L < 0)
    I_i,j-1 + A_ij + R_ij - o_ij <= K_i                        (load must fit; o = returned)
    0 <= u_ij <= D_ij,  I_ij >= 0,  0 <= o_ij <= A_ij + R_ij
    r_ik <= K_i y_ik,  y_ik in {0,1}
    sum_i r_ik <= B_k ;  sum_i tau_i y_ik <= H ;  sum_i y_ik <= V_max (optional)
    min sum p u + h I + eps o + f y
Only the k = 0 orders are executed; the model is re-solved the next day.
"""
from __future__ import annotations

import os
import re
import tempfile
import time

import numpy as np
import pulp


def _parse_cbc_log(path: str) -> dict:
    out = {"gap": np.nan, "time_limit_hit": False}
    try:
        txt = open(path, encoding="utf-8", errors="ignore").read()
    except OSError:
        return out
    out["time_limit_hit"] = "Stopped on time" in txt
    m_obj = re.search(r"Objective value:\s+([-\d.eE+]+)", txt)
    m_lb = re.search(r"Lower bound:\s+([-\d.eE+]+)", txt)
    if "Optimal solution found" in txt:
        out["gap"] = 0.0
    if m_obj and m_lb:
        ob, lb = float(m_obj.group(1)), float(m_lb.group(1))
        out["gap"] = abs(ob - lb) / max(abs(ob), 1e-9)
    return out


def make_solver(name: str, time_limit: float, gap: float, log_path: str | None = None):
    """HiGHS (via highspy) or CBC, both through PuLP. Never pass `threads` to the bundled
    Windows CBC binary: it hangs inside the feasibility pump."""
    if name.lower() == "highs":
        if "HiGHS" in pulp.listSolvers(onlyAvailable=True):
            return pulp.HiGHS(msg=False, timeLimit=time_limit, gapRel=gap)
        import warnings
        warnings.warn("HiGHS (highspy) not available -> falling back to CBC", RuntimeWarning)
    return pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit, gapRel=gap, logPath=log_path)


def solve_multiperiod(I0, K, D, A, L: int, p, h, f, B: float, tau, H: float | None,
                      v_max: int | None = None, time_limit: float = 30, gap: float = 0.01,
                      overflow_pen: float = 1e-3, solver: str = "HiGHS") -> dict:
    I0, K = np.asarray(I0, float), np.asarray(K, float)
    D, A = np.asarray(D, float), np.asarray(A, float)
    n, T = D.shape
    p, h, f, tau = (np.broadcast_to(np.asarray(a, float), (n,)) for a in (p, h, f, tau))
    K_orders = [k for k in range(T) if k + L <= T]

    m = pulp.LpProblem("replenish", pulp.LpMinimize)
    r = {(i, k): pulp.LpVariable(f"r_{i}_{k}", 0) for i in range(n) for k in K_orders}
    y = {(i, k): pulp.LpVariable(f"y_{i}_{k}", cat="Binary") for i in range(n) for k in K_orders}
    I = {(i, j): pulp.LpVariable(f"I_{i}_{j}", 0) for i in range(n) for j in range(1, T + 1)}
    u = {(i, j): pulp.LpVariable(f"u_{i}_{j}", 0, D[i, j - 1]) for i in range(n) for j in range(1, T + 1)}
    o = {(i, j): pulp.LpVariable(f"o_{i}_{j}", 0) for i in range(n) for j in range(1, T + 1)}

    m += (pulp.lpSum(p[i] * u[i, j] + h[i] * I[i, j] + overflow_pen * o[i, j]
                     for i in range(n) for j in range(1, T + 1))
          + pulp.lpSum(f[i] * y[i, k] for i in range(n) for k in K_orders))
    for i in range(n):
        for j in range(1, T + 1):
            prev = I0[i] if j == 1 else I[i, j - 1]
            arr = A[i, j - 1] + (r[i, j - L] if (j - L) in K_orders else 0)
            m += I[i, j] == prev + arr - o[i, j] - D[i, j - 1] + u[i, j]
            m += prev + arr - o[i, j] <= K[i]
            m += o[i, j] <= arr
        for k in K_orders:
            # tight big-M: an order arriving in period k+L never needs to exceed the remaining
            # horizon demand (more would only add holding cost), nor capacity, nor the budget
            big_m = min(K[i], B, float(D[i, k + L - 1:].sum()))
            m += r[i, k] <= big_m * y[i, k]
    for k in K_orders:
        m += pulp.lpSum(r[i, k] for i in range(n)) <= B
        if H is not None:
            m += pulp.lpSum(tau[i] * y[i, k] for i in range(n)) <= H
        if v_max is not None:
            m += pulp.lpSum(y[i, k] for i in range(n)) <= v_max

    fd, log = tempfile.mkstemp(suffix=".log")
    os.close(fd)
    t0 = time.time()
    m.solve(make_solver(solver, time_limit, gap, log))
    dt = time.time() - t0
    info = _parse_cbc_log(log)
    if getattr(m, "solverModel", None) is not None:      # HiGHS: read gap from the solver
        try:
            info["gap"] = float(m.solverModel.getInfo().mip_gap)
        except Exception:
            pass
        info["time_limit_hit"] = dt >= 0.98 * time_limit
    os.remove(log)
    status = pulp.LpStatus[m.status]
    if 0 not in K_orders or status not in ("Optimal", "Not Solved") or m.objective.value() is None:
        return {"r": np.zeros(n), "y": np.zeros(n, bool), "status": status, "objective": np.nan,
                "solve_sec": dt, **info}
    r0 = np.array([max(r[i, 0].value() or 0.0, 0.0) for i in range(n)])
    y0 = np.array([round(y[i, 0].value() or 0.0) for i in range(n)]).astype(bool)
    r0[~y0] = 0.0
    r0 = np.minimum(r0, K)
    return {"r": r0, "y": y0, "status": status, "objective": pulp.value(m.objective),
            "solve_sec": dt, **info}
