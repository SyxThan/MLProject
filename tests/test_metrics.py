"""Metric formulas against hand-computed values; significance tests sanity."""
import numpy as np
import pandas as pd
import pytest

from src.forecasting.metrics import (bootstrap_wape_diff, diebold_mariano, holm, point_metrics,
                                     quantile_table, sign_flip_test)


def test_point_metrics_hand_computed():
    y = np.array([10.0, 20.0, 30.0])
    p = np.array([12.0, 18.0, 30.0])
    m = point_metrics(y, p)
    assert m["MAE"] == pytest.approx(4 / 3)
    assert m["RMSE"] == pytest.approx(np.sqrt(8 / 3))
    assert m["WAPE"] == pytest.approx(4 / 60 * 100)
    assert m["sMAPE"] == pytest.approx((2 * 2 / 22 + 2 * 2 / 38 + 0) / 3 * 100)
    assert m["Bias%"] == pytest.approx(0.0)


def test_pinball_and_coverage():
    fc = pd.DataFrame({"model": "q", "y_obs": True, "y_target": [10.0, 20.0],
                       "p50": [12.0, 18.0], "p80": [15.0, 25.0], "p90": [9.0, 30.0]})
    t = quantile_table(fc).iloc[0]
    # q=0.9: e = y - p = [1, -10] -> max(0.9*1, -0.1*1)=0.9 ; max(-9, 1.0)=1.0 -> mean 0.95
    assert t["pinball_0.9"] == pytest.approx(0.95)
    assert t["coverage_0.9"] == pytest.approx(0.5)
    assert t["coverage_0.8"] == pytest.approx(1.0)


def _two_models(n_orig=12, worse=1.2, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for o in range(n_orig):
        od = pd.Timestamp("2000-01-02") + pd.Timedelta(days=7 * o)
        for a in range(5):
            for h in range(1, 8):
                y = rng.uniform(50, 150)
                e = rng.normal(0, 10)
                base = dict(atm_id=f"A{a}", origin_date=od, target_date=od + pd.Timedelta(days=h),
                            horizon=h, y_target=y, y_obs=True)
                rows.append({**base, "model": "good", "mean": y + e})
                rows.append({**base, "model": "bad", "mean": y + e * worse})
    return pd.DataFrame(rows)


def test_bootstrap_and_signflip_detect_clear_difference():
    fc = _two_models()
    b = bootstrap_wape_diff(fc, "good", "bad", reps=999)
    assert b["wape_diff"] < 0 and b["ci_high"] < 0
    assert 0 < b["p_value"] < 0.01                     # +1 correction: never exactly 0
    s = sign_flip_test(fc, "good", "bad")
    assert s["origins_a_better"] == 12
    assert s["p_value"] == pytest.approx(2 / 2 ** 12)  # exact two-sided minimum


def test_identical_models_not_significant():
    fc = _two_models(worse=1.0)
    assert sign_flip_test(fc, "good", "bad")["p_value"] == pytest.approx(1.0)
    dm = diebold_mariano(fc, "good", "bad")
    assert np.isnan(dm["DM_stat"]) or abs(dm["DM_stat"]) < 1e-6


def test_diebold_mariano_sign_and_finite():
    dm = diebold_mariano(_two_models(), "good", "bad")
    assert np.isfinite(dm["DM_stat"]) and dm["DM_stat"] < 0 and dm["p_value"] < 0.05


def test_holm_matches_definition():
    adj = holm([0.01, 0.04, 0.03, 0.20])
    np.testing.assert_allclose(adj, [0.04, 0.09, 0.09, 0.20])
