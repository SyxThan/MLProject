"""Demand-profile clusters (NOT real location types): K-Means on train-period behaviour."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

DOM_BINS = [0, 7, 14, 21, 25, 31]


def profile_matrix(df: pd.DataFrame, train_end: str) -> pd.DataFrame:
    tr = df[df["date"] <= pd.Timestamp(train_end)].copy()
    tr["rel"] = tr["y"] / tr.groupby("atm_id")["y"].transform("mean")
    dow = tr.pivot_table(index="atm_id", columns=tr["date"].dt.dayofweek, values="rel")
    dow.columns = [f"dow_{c}" for c in dow.columns]
    b = pd.cut(tr["date"].dt.day, DOM_BINS, labels=False)
    dom = tr.pivot_table(index="atm_id", columns=b, values="rel")
    dom.columns = [f"dom_b{c}" for c in dom.columns]
    stats = tr.groupby("atm_id")["y"].agg(["mean", "std"])
    cv = (stats["std"] / stats["mean"]).rename("cv")
    return pd.concat([dow, dom, cv], axis=1)


def profile_clusters(df: pd.DataFrame, train_end: str, k: int, seed: int) -> pd.DataFrame:
    return fit_profile_kmeans(df, train_end, k, seed)[0]


def fit_profile_kmeans(df: pd.DataFrame, train_end: str, k: int, seed: int):
    """K-Means on train-period profiles. Returns (cluster table, fitted model) so that ATMs
    the model has never seen can later be assigned with `assign_profile_clusters`."""
    M = profile_matrix(df, train_end)
    scaler = StandardScaler().fit(M)
    km = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(scaler.transform(M))
    # relabel clusters by size (0 = largest) for stable naming
    order = pd.Series(km.labels_).value_counts().index
    remap = {old: new for new, old in enumerate(order)}
    out = M.copy()
    out["cluster"] = [remap[l] for l in km.labels_]
    return out.reset_index().rename(columns={"index": "atm_id"}), (list(M.columns), scaler, km, remap)


def assign_profile_clusters(df: pd.DataFrame, train_end: str, fitted) -> pd.DataFrame:
    """Nearest-centroid cluster for new ATMs, from their own train-period profile only."""
    cols, scaler, km, remap = fitted
    M = profile_matrix(df, train_end).reindex(columns=cols)
    out = M.copy()
    out["cluster"] = [remap[l] for l in km.predict(scaler.transform(M.fillna(M.mean())))]
    return out.reset_index().rename(columns={"index": "atm_id"})
