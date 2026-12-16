import numpy as np
import pandas as pd

from src.forecasting.clusters import assign_profile_clusters, fit_profile_kmeans
from src.forecasting.generalization import atm_folds, load_external


def test_atm_folds_disjoint_and_complete():
    ids = [f"T{i}" for i in range(1, 112)]
    folds = atm_folds(ids, 5, seed=42)
    flat = [a for f in folds for a in f]
    assert sorted(flat) == sorted(ids) and len(set(flat)) == len(flat)
    assert max(map(len, folds)) - min(map(len, folds)) <= 1
    assert folds == atm_folds(ids, 5, seed=42)


def _panel(n_atm=12, n_days=120, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2015-01-01", periods=n_days)
    rows = []
    for i in range(n_atm):
        base = 10 + i
        y = base * (1 + 0.3 * (dates.dayofweek < 5)) * rng.uniform(0.8, 1.2, n_days)
        rows.append(pd.DataFrame({"atm_id": f"R{i}", "date": dates, "y": y}))
    return pd.concat(rows, ignore_index=True)


def test_unseen_cluster_assignment_ignores_future():
    df = _panel()
    train_end = "2015-03-01"
    seen = df[df["atm_id"].isin([f"R{i}" for i in range(8)])]
    new = df[~df["atm_id"].isin(seen["atm_id"])]
    _, fitted = fit_profile_kmeans(seen, train_end, k=2, seed=1)
    a = assign_profile_clusters(new, train_end, fitted)
    future = new.copy()
    future.loc[future["date"] > train_end, "y"] *= 50     # changing the future...
    b = assign_profile_clusters(future, train_end, fitted)
    assert (a["cluster"].to_numpy() == b["cluster"].to_numpy()).all()   # ...changes nothing


def test_load_external_missing_days_are_missing(tmp_path):
    dates = pd.date_range("2015-01-01", periods=30)
    full = pd.DataFrame({"atm_id": 1, "trxn_date": dates, "trxn_amt_rub": 5.0, "trxn_cnt": 3})
    sparse = full.assign(atm_id=2).iloc[::3]                 # 10/30 days observed
    p = tmp_path / "ext.csv"
    pd.concat([full.drop(index=[3]), sparse]).to_csv(p, index=False)
    clean, cov = load_external(p, "2015-01-01", "2015-01-30", min_coverage=0.9)
    assert set(clean["atm_id"]) == {"R1"}                    # sparse ATM dropped
    assert clean["is_imputed"].sum() == 1                    # the dropped day is imputed, not 0
    assert cov.set_index("atm_id").loc[2, "kept"] == False   # noqa: E712
