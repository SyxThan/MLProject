"""Spike labels use only same-weekday history <= t0 for the reference level."""
import numpy as np
import pandas as pd

from src.data.prepare import calendar_frame
from src.forecasting.features import build_features
from src.forecasting.spike import choose_threshold, spike_frame, spike_labels

T, N = 150, 2
DATES = pd.date_range("2000-01-03", periods=T)
CAL = calendar_frame(str(DATES[0].date()), str((DATES[-1] + pd.Timedelta(days=14)).date()))


def test_label_definition_and_no_lookahead():
    Y = np.full((N, T), 10.0)
    Y[:, 100] = 20.0                                   # a spike on day 100
    X = build_features(Y, DATES, ["A", "B"], np.array([95]), CAL)
    lab = spike_labels(X)
    assert lab[X["target_idx"].to_numpy() == 100].all() and lab[X["target_idx"].to_numpy() != 100].sum() == 0
    Y2 = Y.copy(); Y2[:, 96:] *= 3.0                    # change the future -> reference level unchanged
    X2 = build_features(Y2, DATES, ["A", "B"], np.array([95]), CAL)
    np.testing.assert_allclose(X["sdw_mean_8"], X2["sdw_mean_8"])


def test_spike_frame_and_threshold():
    rng = np.random.default_rng(0)
    Y = rng.gamma(10, 2, size=(N, T))
    X = build_features(Y, DATES, ["A", "B"], np.arange(60, 140), CAL)
    D, y = spike_frame(X)
    assert len(D) == len(y) and set(np.unique(y)) <= {0, 1}
    p = np.clip(y * 0.6 + rng.uniform(0, 0.4, len(y)), 0, 1)
    t = choose_threshold(y, p, cost_fn=5, cost_fp=1)
    assert 0 < t["thr_cost"] <= t["thr_f1"] + 0.3
    assert abs(t["bayes_thr_cost"] - 1 / 6) < 1e-9
