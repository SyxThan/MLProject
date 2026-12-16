"""test_no_leakage: every y-derived feature value must come from a date <= origin t0."""
import numpy as np
import pandas as pd

from src.forecasting.features import build_features, feature_columns, origin_grid

T, N = 200, 3
DATES = pd.date_range("2000-01-03", periods=T)
IDS = [f"T{i}" for i in range(N)]


def _y_cols(df):
    return [c for c in feature_columns(df) if c != "horizon"]


def test_no_leakage_date_index_encoding():
    # y[a, t] = t  -> each lag/sdw feature literally equals the day index it read.
    Y = np.tile(np.arange(T, dtype=float), (N, 1))
    origins = origin_grid(DATES, DATES[0], DATES[-1], min_history=56)
    df = build_features(Y, DATES, IDS, origins, normalise=False)
    point_cols = [c for c in _y_cols(df) if c.startswith(("lag_o", "sdw_"))]
    for c in point_cols:
        assert (df[c] <= df["origin_idx"]).all(), c
    # rolling stats: on an increasing series the max of the window is its last day
    for c in [c for c in _y_cols(df) if c.startswith(("rmean", "rmed"))]:
        assert (df[c] <= df["origin_idx"]).all(), c
    assert (df["target_idx"] > df["origin_idx"]).all()


def test_no_leakage_future_perturbation():
    rng = np.random.default_rng(0)
    Y = rng.gamma(5, 4, size=(N, T))
    for t0 in [60, 100, 150, 190]:
        Y2 = Y.copy()
        Y2[:, t0 + 1:] = rng.gamma(5, 40, size=(N, T - t0 - 1))   # wildly different future
        a = build_features(Y, DATES, IDS, np.array([t0]))
        b = build_features(Y2, DATES, IDS, np.array([t0]))
        cols = _y_cols(a) + ["scale"]
        pd.testing.assert_frame_equal(a[cols], b[cols])
        # ...while the targets do change, proving the perturbation hit the target window
        assert not np.allclose(a["y_target"], b["y_target"])


def test_inference_rows_beyond_data():
    Y = np.ones((N, T))
    df = build_features(Y, DATES, IDS, np.array([T - 1]))
    assert df["y_target"].isna().all() and not df["y_obs"].any()
    assert df[_y_cols(df)].notna().all().all()


def test_holdout_rows_have_complete_features():
    from src.data.prepare import calendar_frame
    Y = np.ones((N, T))
    cal = calendar_frame(str(DATES[0].date()), str((DATES[-1] + pd.Timedelta(days=14)).date()))
    df = build_features(Y, DATES, IDS, np.array([T - 2]), cal=cal)
    assert df[feature_columns(df)].notna().all().all()
