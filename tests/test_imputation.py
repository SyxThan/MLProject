import numpy as np
import pandas as pd

from src.data.nn5_loader import impute_past_only


def _frame(y):
    return pd.DataFrame(
        {"atm_id": "T1", "date": pd.date_range("2000-01-03", periods=len(y)), "y": y}
    )


def test_imputation_uses_only_past():
    y = np.arange(1, 30, dtype=float)
    y[20] = np.nan
    base = impute_past_only(_frame(y))["y"].to_numpy()
    # Changing every value AFTER the gap must not change the imputed value.
    y2 = y.copy()
    y2[21:] = 1e6
    alt = impute_past_only(_frame(y2))["y"].to_numpy()
    assert base[20] == alt[20]
    assert base[20] == np.median([y[13], y[6]])


def test_zeros_flagged_and_filled():
    y = np.full(21, 5.0)
    y[14] = 0.0
    out = impute_past_only(_frame(y), zeros_as_missing=True)
    assert out["is_imputed"].sum() == 1
    assert out["y"].iloc[14] == 5.0
