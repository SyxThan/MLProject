"""Simulation invariants: conservation, capacity, budget, no look-ahead guard, oracle sanity."""
import numpy as np
import pandas as pd
import pytest

from src.simulation.demand_paths import planning_inputs
from src.simulation.simulator import SimSetup, simulate

N, ND = 4, 21
DATES = pd.date_range("2000-03-01", periods=ND)
ORIGINS = DATES - pd.Timedelta(days=1)
rng = np.random.default_rng(1)
ACTUAL = rng.uniform(50, 150, size=(N, ND))


def _plan_oracle():
    pt = np.zeros((ND, N, 7))
    for o in range(ND):
        for h in range(7):
            t = min(o + h, ND - 1)            # origin o -> day o-1; target day index o-1+h+1
            pt[o, :, h] = ACTUAL[:, t]
    return planning_inputs(pt, None, 0.9, 0, 0)


def _setup(plan, B=600.0, L=1, v_max=None):
    return SimSetup(atm_ids=[f"A{i}" for i in range(N)], dates=DATES, actual=ACTUAL, plan=plan,
                    plan_origins=ORIGINS, K=np.full(N, 600.0), I0=np.full(N, 300.0),
                    tau=np.full(N, 1.0), p=0.05, h=0.000164, f=2.0, B=B, L=L, H=8.0, v_max=v_max,
                    solver={"name": "HiGHS", "time_limit": 5, "gap": 0.0})


@pytest.mark.parametrize("policy,kw", [("periodic", {"period": 3}), ("rop", {"z": 1.645, "cover_days": 3}),
                                       ("milp", {})])
@pytest.mark.parametrize("L", [1, 2])
def test_invariants(policy, kw, L):
    s = _setup(_plan_oracle(), L=L, v_max=2)
    log, k = simulate(s, policy, **kw)
    g = log.groupby("atm_id")
    # cash conservation per ATM: I0 + loaded - served = final cash
    final = g["cash_end"].last()
    assert np.allclose(300.0 + g["loaded"].sum() - g["served"].sum(), final)
    assert (log["cash_end"] <= 600.0 + 1e-6).all() and (log["cash_end"] >= -1e-9).all()
    assert ((log["unmet"] >= -1e-9) & (log["unmet"] <= log["demand"] + 1e-9)).all()
    daily = log.groupby("date")
    assert (daily["arrival"].sum() <= s.B + 1e-3).all()         # orders placed day d arrive d+L
    assert (daily["visit"].sum() <= 2).all()                     # V_max
    assert k["total_cost"] == pytest.approx(k["holding_cost"] + k["shortage_cost"] + k["fixed_cost"])


def test_lookahead_guard_rejects_misaligned_plan():
    s = _setup(_plan_oracle())
    s.plan_origins = ORIGINS + pd.Timedelta(days=1)     # plan made one day "in the future"
    with pytest.raises(AssertionError):
        simulate(s, "rop", z=1.0, cover_days=3)


def test_oracle_milp_with_ample_budget_has_no_stockouts():
    s = _setup(_plan_oracle(), B=5000.0)
    log, k = simulate(s, "milp")
    # first day is served from I0 only; afterwards the perfect-information MILP never runs out
    assert log[log["date"] > DATES[0]]["unmet"].sum() == pytest.approx(0, abs=1e-6)


def test_planning_demand_is_cumulative_quantile_not_sum_of_daily_quantiles():
    pt = np.full((2, 3, 7), 100.0)
    blocks = np.random.default_rng(0).normal(0, 0.3, size=(5000, 7))
    p90 = planning_inputs(pt, blocks, 0.9, 4000, 0)
    p50 = planning_inputs(pt, blocks, 0.5, 4000, 0)
    assert (p90["D_eff"] >= -1e-9).all()
    week90 = p90["D_eff"].sum(-1)
    # independent daily errors: the 90% quantile of the weekly total is far below 7 x daily P90
    daily_p90 = 100 * (1 + np.quantile(blocks, 0.9, axis=0)).sum()
    assert (week90 < 0.9 * daily_p90).all()
    assert (week90 > p50["D_eff"].sum(-1)).all()
