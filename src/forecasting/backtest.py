"""Rolling-origin backtest framework (direct multi-horizon, fit once per stage)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .features import build_features, origin_grid, to_wide


@dataclass
class Panel:
    Y: np.ndarray          # imputed values (n_atm, T)
    obs: np.ndarray        # True where the value was actually observed
    dates: pd.DatetimeIndex
    atm_ids: list[str]
    cal: pd.DataFrame

    @classmethod
    def from_long(cls, df: pd.DataFrame, cal: pd.DataFrame) -> "Panel":
        Y, dates, ids = to_wide(df, "y")
        imp, _, _ = to_wide(df.assign(imp=df["is_imputed"].astype(float)), "imp")
        return cls(Y, imp == 0, dates, ids, cal)

    def features(self, origins: np.ndarray) -> pd.DataFrame:
        return build_features(self.Y, self.dates, self.atm_ids, origins, self.cal, obs=self.obs)


def stage_frames(panel: Panel, cfg: dict) -> dict[str, pd.DataFrame]:
    """train    : daily origins, all targets <= train end         (fit for tuning)
       val      : weekly origins, targets inside validation        (tuning)
       trainval : daily origins, all targets <= validation end     (final fit)
       backtest : weekly origins, targets inside test_backtest     (reporting)"""
    s, H = cfg["splits"], cfg["backtest"]["horizon"]
    step = cfg["backtest"]["origin_step_days"]
    mh = cfg["forecasting"]["min_history_days"]
    d = panel.dates
    day = pd.Timedelta(days=1)

    def last_origin(end):  # last origin whose 7 targets all lie <= end
        return pd.Timestamp(end) - H * day

    o_train = origin_grid(d, d[0], last_origin(s["train"]["end"]), 1, mh)
    o_trval = origin_grid(d, d[0], last_origin(s["validation"]["end"]), 1, mh)
    o_val = origin_grid(d, pd.Timestamp(s["validation"]["start"]) - day,
                        last_origin(s["validation"]["end"]), step, mh)
    o_bt = origin_grid(d, pd.Timestamp(s["test_backtest"]["start"]) - day,
                       last_origin(s["test_backtest"]["end"]), step, mh)
    assert len(o_bt) == cfg["backtest"]["n_origins"], len(o_bt)
    # supplementary: every day as origin (removes horizon <-> weekday confounding,
    # since weekly origins are all Sundays)
    o_bt_daily = origin_grid(d, pd.Timestamp(s["test_backtest"]["start"]) - day,
                             last_origin(s["test_backtest"]["end"]), 1, mh)
    # daily-origin validation: calibration set for conformal residual quantiles
    o_val_daily = origin_grid(d, pd.Timestamp(s["validation"]["start"]) - day,
                              last_origin(s["validation"]["end"]), 1, mh)
    frames = {k: panel.features(o) for k, o in
              [("train", o_train), ("val", o_val), ("val_daily", o_val_daily),
               ("trainval", o_trval), ("backtest", o_bt), ("backtest_daily", o_bt_daily)]}
    # guard: fitting frames never contain targets beyond their stage
    assert frames["train"]["target_date"].max() <= pd.Timestamp(s["train"]["end"])
    assert frames["trainval"]["target_date"].max() <= pd.Timestamp(s["validation"]["end"])
    assert frames["backtest"]["origin_date"].min() >= pd.Timestamp(s["validation"]["end"])
    return frames


def holdout_frames(panel: Panel, cfg: dict) -> dict[str, pd.DataFrame]:
    """fullfit : daily origins, all targets <= test_backtest end (final refit, tuned params)
       holdout : daily origins from the last backtest day to the day before the data ends;
                 used by the operational simulation (targets past the data are NaN)."""
    s, H = cfg["splits"], cfg["backtest"]["horizon"]
    mh = cfg["forecasting"]["min_history_days"]
    d, day = panel.dates, pd.Timedelta(days=1)
    bt_end = pd.Timestamp(s["test_backtest"]["end"])
    o_full = origin_grid(d, d[0], bt_end - H * day, 1, mh)
    o_hold = origin_grid(d, bt_end, d[-2], 1, mh, require_target=False)
    fr = {"fullfit": panel.features(o_full), "holdout": panel.features(o_hold)}
    assert fr["fullfit"]["target_date"].max() <= bt_end
    assert fr["holdout"]["origin_date"].min() == bt_end
    return fr


def fit_rows(X: pd.DataFrame) -> pd.DataFrame:
    """Train only on observed targets with a valid scale."""
    return X[X["y_obs"] & (X["scale"] > 0)].reset_index(drop=True)


def christmas_mask(fc: pd.DataFrame, cfg: dict) -> pd.Series:
    w = cfg["backtest"]["christmas_window"]
    return fc["target_date"].between(pd.Timestamp(w["start"]), pd.Timestamp(w["end"]))
