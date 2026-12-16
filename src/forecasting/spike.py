"""Side task (classification, course Slides 3/5/6/7 + Model-assessment): will the target day
be a DEMAND SPIKE?

Label  y = 1  if  y[target] > ratio * mean(y[target-7k], k=1..8)   (ratio = 1.3)
The reference level uses only same-weekday values <= t0, and every feature comes from the
leak-free direct multi-horizon frame (features.py), so the task has the same no-look-ahead
guarantees as the regression models. A spike forecast is operationally useful: it flags
ATM-days that need extra cash on top of the point forecast.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn import metrics as skm

from .features import feature_columns
from .models import _design


def spike_labels(X: pd.DataFrame, ratio: float = 1.3) -> np.ndarray:
    return (X["y_target_norm"] > ratio * X["sdw_mean_8"]).astype(int).to_numpy()


def spike_frame(X: pd.DataFrame, ratio: float = 1.3) -> tuple[pd.DataFrame, np.ndarray]:
    """Rows with an observed target; returns (feature matrix, labels)."""
    X = X[X["y_obs"] & (X["scale"] > 0)].reset_index(drop=True)
    D = _design(X, feature_columns(X))
    for c in [c for c in X.columns if c.startswith("cluster_")]:
        D[c] = X[c].to_numpy()
    return D, spike_labels(X, ratio)


def make_classifiers(seed: int = 42, svm_rows: int = 20000) -> dict:
    """Course classifiers (+ RF). Each is a sklearn Pipeline with scaling where needed."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import GaussianNB
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier
    return {
        "logistic_regression": (make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)), None),
        "gaussian_nb": (make_pipeline(StandardScaler(), GaussianNB()), None),
        "svm_rbf": (make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale",
                                                        probability=True, random_state=seed)), svm_rows),
        "decision_tree": (DecisionTreeClassifier(max_depth=6, min_samples_leaf=100, random_state=seed), None),
        "random_forest": (RandomForestClassifier(n_estimators=200, min_samples_leaf=20, max_features="sqrt",
                                                 n_jobs=-1, random_state=seed), None),
    }


def fit_classifier(est, D: pd.DataFrame, y: np.ndarray, max_rows: int | None, seed: int = 42):
    if max_rows and len(D) > max_rows:
        idx = np.random.default_rng(seed).choice(len(D), max_rows, replace=False)
        D, y = D.iloc[idx], y[idx]
    return est.fit(D.to_numpy(), y)


def classification_report_row(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = skm.confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {"threshold": thr, "accuracy": skm.accuracy_score(y, yhat),
            "precision": skm.precision_score(y, yhat, zero_division=0),
            "recall": skm.recall_score(y, yhat, zero_division=0),
            "f1": skm.f1_score(y, yhat, zero_division=0),
            "roc_auc": skm.roc_auc_score(y, p), "pr_auc": skm.average_precision_score(y, p),
            "brier": skm.brier_score_loss(y, p), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "positive_rate": y.mean()}


def choose_threshold(y: np.ndarray, p: np.ndarray, cost_fn: float = 5.0, cost_fp: float = 1.0) -> dict:
    """Thresholds chosen on VALIDATION: (a) max F1, (b) min expected cost with a missed spike
    (stockout risk) costing `cost_fn` times a false alarm (extra idle cash)."""
    grid = np.linspace(0.02, 0.9, 89)
    f1 = [skm.f1_score(y, (p >= t).astype(int), zero_division=0) for t in grid]
    cost = []
    for t in grid:
        yhat = (p >= t).astype(int)
        fn = ((yhat == 0) & (y == 1)).sum()
        fp = ((yhat == 1) & (y == 0)).sum()
        cost.append(cost_fn * fn + cost_fp * fp)
    return {"thr_f1": float(grid[int(np.argmax(f1))]), "thr_cost": float(grid[int(np.argmin(cost))]),
            "bayes_thr_cost": cost_fp / (cost_fp + cost_fn)}
