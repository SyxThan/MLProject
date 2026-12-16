import numpy as np
import pytest

from src.optimization.allocation import check_solution, solve_allocation

IDS = ["A", "B", "C", "D"]
I = np.array([50.0, 300.0, 10.0, 0.0])
K = np.array([800.0, 800.0, 600.0, 500.0])
D = np.array([400.0, 100.0, 350.0, 200.0])
COST = dict(p=0.05, h=0.000164, f=2.0)


@pytest.mark.parametrize("mode", ["new_cash", "network_cash"])
@pytest.mark.parametrize("B", [0.0, 500.0, 1e6])
def test_constraints_hold(mode, B):
    sol, info = solve_allocation(IDS, I, K, D, B=B, budget_mode=mode, **COST)
    assert info["status"] == "Optimal"
    assert check_solution(sol, B, mode) == []


def test_zero_budget_means_no_loads():
    sol, info = solve_allocation(IDS, I, K, D, B=0.0, **COST)
    assert sol["load_amount"].sum() == pytest.approx(0, abs=1e-6)
    assert sol["unmet_expected"].sum() == pytest.approx(np.clip(D - I, 0, None).sum(), abs=1e-4)


def test_excess_budget_covers_all_demand():
    sol, info = solve_allocation(IDS, I, K, D, B=1e6, **COST)
    assert sol["unmet_expected"].sum() == pytest.approx(0, abs=1e-4)
    assert not sol.loc[sol["atm_id"] == "B", "replenish"].item()   # B has enough cash


def test_tight_budget_goes_to_largest_shortfall_first():
    # B=200 (+delta 100) < A shortfall (350): all cash goes to A, more budget lowers cost by p
    sol, info = solve_allocation(IDS, I, K, D, B=200.0, **COST)
    assert info["budget_used"] == pytest.approx(200.0, abs=1e-4)
    assert info["budget_marginal_value"] == pytest.approx(-0.05, abs=1e-3)
    assert sol.set_index("atm_id").loc["A", "priority"] == 1
