"""Baselines and linear ML model. Every model maps a feature frame -> point forecast (NN5 units).
Models that learn are fitted on the normalised target y / scale."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import feature_columns


def seasonal_naive(X: pd.DataFrame) -> np.ndarray:
    """y[target - 7] (always <= t0 for h <= 7)."""
    return (X["sdw_1"] * X["scale"]).to_numpy()


def dow_mean(X: pd.DataFrame, weeks: int = 8) -> np.ndarray:
    """Business baseline: mean of the last `weeks` same-weekday values."""
    cols = [f"sdw_{k}" for k in range(1, weeks + 1)]
    return (X[cols].mean(axis=1) * X["scale"]).to_numpy()


def _design(X: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Linear design: numeric features + one-hot weekday / horizon / day-of-month bucket."""
    D = X[cols].copy()
    for c, cats in [("day_of_week", range(7)), ("horizon", range(1, 8))]:
        for v in cats:
            D[f"{c}={v}"] = (X[c] == v).astype(float)
    D["dom_bucket"] = pd.cut(X["day_of_month"], [0, 7, 14, 21, 25, 31], labels=False)
    for v in range(5):
        D[f"dom_b={v}"] = (D["dom_bucket"] == v).astype(float)
    return D.drop(columns=["dom_bucket", "day_of_week", "horizon", "day_of_month"])


class RidgeDirect:
    name = "ridge"

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit(self, X: pd.DataFrame) -> "RidgeDirect":
        self.cols = feature_columns(X)
        D = _design(X, self.cols)
        self.design_cols = list(D.columns)
        self.model = make_pipeline(StandardScaler(), Ridge(alpha=self.alpha))
        self.model.fit(D.to_numpy(), X["y_target_norm"].to_numpy())
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        D = _design(X, self.cols)[self.design_cols]
        return np.clip(self.model.predict(D.to_numpy()), 0, None) * X["scale"].to_numpy()


class DesignModel:
    """Any sklearn regressor on the standardised linear design (same inputs as Ridge):
    OLS (LinearRegression), KNN (KNeighborsRegressor), SVR (RBF kernel). KNN/SVR scale
    poorly with n, so they are trained on a random subsample of `max_rows` rows."""

    def __init__(self, name: str, estimator, max_rows: int | None = None, seed: int = 42):
        self.name, self.estimator, self.max_rows, self.seed = name, estimator, max_rows, seed

    def fit(self, X: pd.DataFrame) -> "DesignModel":
        if self.max_rows and len(X) > self.max_rows:
            X = X.sample(self.max_rows, random_state=self.seed)
        self.cols = feature_columns(X)
        D = _design(X, self.cols)
        self.design_cols = list(D.columns)
        self.model = make_pipeline(StandardScaler(), self.estimator)
        self.model.fit(D.to_numpy(), X["y_target_norm"].to_numpy())
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        D = _design(X, self.cols)[self.design_cols]
        return np.clip(self.model.predict(D.to_numpy()), 0, None) * X["scale"].to_numpy()


def make_course_model(name: str, seed: int = 42, **params):
    """Course (syllabus) regressors on the same features / targets as every other model."""
    from sklearn.linear_model import LinearRegression
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.svm import SVR
    if name == "linear_ols":
        return DesignModel(name, LinearRegression())
    if name == "knn":
        return DesignModel(name, KNeighborsRegressor(n_neighbors=params.get("k", 20), weights="distance",
                                                     n_jobs=-1), max_rows=params.get("max_rows", 60000), seed=seed)
    if name == "svr":
        return DesignModel(name, SVR(kernel="rbf", C=params.get("C", 1.0), epsilon=params.get("epsilon", 0.05),
                                     gamma="scale", cache_size=1000), max_rows=params.get("max_rows", 15000), seed=seed)
    if name == "decision_tree":
        return TreeDirect(seed=seed, **params)
    raise ValueError(name)


def to_long(X: pd.DataFrame, model: str, mean: np.ndarray) -> pd.DataFrame:
    """Standard forecast schema (point models: p50 = mean, p80/p90 empty)."""
    out = X[["atm_id", "origin_date", "target_date", "horizon", "y_target", "y_obs"]].copy()
    out["model"] = model
    out["mean"] = mean
    out["p50"] = mean
    out["p80"] = np.nan
    out["p90"] = np.nan
    return out


# ----------------------------------------------------------------------------- tree models
def add_static(X: pd.DataFrame, clusters: pd.DataFrame, atm_categories: list[str]) -> pd.DataFrame:
    """Attach demand-profile cluster and ATM identity (categorical, fixed category list)."""
    X = X.merge(clusters[["atm_id", "cluster"]], on="atm_id", how="left")
    for k in sorted(clusters["cluster"].unique()):      # one-hot: cluster ids are nominal
        X[f"cluster_{k}"] = (X["cluster"] == k).astype(float)
    X["atm_cat"] = pd.Categorical(X["atm_id"], categories=atm_categories)
    return X


def tree_columns(X: pd.DataFrame, use_atm: bool) -> list[str]:
    cl = [c for c in X.columns if c.startswith("cluster_")]
    return feature_columns(X) + cl + (["atm_cat"] if use_atm else [])


class TreeDirect:
    """Single CART regression tree (course Slide6): interpretable, high variance."""
    name = "decision_tree"

    def __init__(self, seed: int = 42, max_depth: int = 8, min_samples_leaf: int = 50):
        from sklearn.tree import DecisionTreeRegressor
        self.model = DecisionTreeRegressor(max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                                           random_state=seed)

    def fit(self, X: pd.DataFrame) -> "TreeDirect":
        self.cols = tree_columns(X, use_atm=False)
        self.model.fit(X[self.cols].to_numpy(float), X["y_target_norm"].to_numpy())
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.clip(self.model.predict(X[self.cols].to_numpy(float)), 0, None) * X["scale"].to_numpy()


class RFDirect:
    name = "random_forest"

    def __init__(self, seed: int = 42, **params):
        from sklearn.ensemble import RandomForestRegressor
        defaults = dict(n_estimators=200, max_features=0.33, min_samples_leaf=10,
                        max_samples=0.3, n_jobs=-1)
        self.params = {**defaults, **params}
        self.model = RandomForestRegressor(random_state=seed, **self.params)

    def fit(self, X: pd.DataFrame) -> "RFDirect":
        self.cols = tree_columns(X, use_atm=False)
        self.model.fit(X[self.cols].to_numpy(float), X["y_target_norm"].to_numpy())
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X[self.cols].to_numpy(float)) * X["scale"].to_numpy()


class XGBDirect:
    """Point (objective=reg:squarederror) or multi-quantile (reg:quantileerror) XGBoost."""

    def __init__(self, seed: int = 42, quantiles: list[float] | None = None,
                 use_atm: bool = True, early_stopping_rounds: int = 50,
                 drop_prefixes: tuple = (), **params):
        import xgboost as xgb
        self.quantiles = quantiles
        self.use_atm = use_atm
        self.drop_prefixes = tuple(drop_prefixes)        # feature-group ablation
        defaults = dict(n_estimators=2000, learning_rate=0.05, max_depth=6, min_child_weight=10,
                        subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                        enable_categorical=True, max_cat_to_onehot=1, n_jobs=-1)
        p = {**defaults, **params}
        if quantiles:
            p.update(objective="reg:quantileerror", quantile_alpha=np.asarray(quantiles))
        else:
            p.setdefault("objective", "reg:absoluteerror")   # L1 = consistent with WAPE and the DL loss
        self.params = p
        self.esr = early_stopping_rounds
        self.model = xgb.XGBRegressor(random_state=seed, **p)

    def fit(self, X: pd.DataFrame, X_val: pd.DataFrame | None = None) -> "XGBDirect":
        self.cols = [c for c in tree_columns(X, self.use_atm)
                     if not (self.drop_prefixes and c.startswith(self.drop_prefixes))]
        kw = {}
        if X_val is not None:
            self.model.set_params(early_stopping_rounds=self.esr)
            kw = dict(eval_set=[(X_val[self.cols], X_val["y_target_norm"])], verbose=False)
        self.model.fit(X[self.cols], X["y_target_norm"], **kw)
        self.best_iteration = getattr(self.model, "best_iteration", None)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """(n,) for point models, (n, n_quantiles) sorted (no crossing) for quantile models."""
        p = np.clip(self.model.predict(X[self.cols]), 0, None)
        s = X["scale"].to_numpy()
        if self.quantiles:
            return np.sort(p, axis=1) * s[:, None]
        return p * s


class ConformalResiduals:
    """Split-conformal style quantiles: point forecast + empirical quantile of normalised
    residuals (y - yhat) / scale, per horizon, from an out-of-sample calibration set."""

    def __init__(self, quantiles: list[float]):
        self.quantiles = quantiles

    def fit(self, X_cal: pd.DataFrame, yhat_cal: np.ndarray) -> "ConformalResiduals":
        r = (X_cal["y_target"].to_numpy() - yhat_cal) / X_cal["scale"].to_numpy()
        d = pd.DataFrame({"h": X_cal["horizon"].to_numpy(), "r": r})[X_cal["y_obs"].to_numpy()]
        self.table = d.groupby("h")["r"].quantile(self.quantiles).unstack()
        return self

    def predict(self, X: pd.DataFrame, yhat: np.ndarray) -> np.ndarray:
        q = self.table.loc[X["horizon"].to_numpy()].to_numpy()
        return np.clip(yhat[:, None] + q * X["scale"].to_numpy()[:, None], 0, None)


class GaussianResiduals:
    """Probabilistic model (course Slide5): normalised residuals r_h = (y - yhat)/scale are
    assumed N(mu_h, sigma_h^2) per horizon; mu, sigma estimated by maximum likelihood
    (sample mean, biased variance). Quantile q = yhat + scale * (mu_h + z_q * sigma_h)."""

    def __init__(self, quantiles: list[float]):
        self.quantiles = quantiles

    def fit(self, X_cal: pd.DataFrame, yhat_cal: np.ndarray) -> "GaussianResiduals":
        r = (X_cal["y_target"].to_numpy() - yhat_cal) / X_cal["scale"].to_numpy()
        d = pd.DataFrame({"h": X_cal["horizon"].to_numpy(), "r": r})[X_cal["y_obs"].to_numpy()]
        g = d.groupby("h")["r"]
        self.mu, self.sigma = g.mean(), np.sqrt(g.apply(lambda v: np.mean((v - v.mean()) ** 2)))
        return self

    def predict(self, X: pd.DataFrame, yhat: np.ndarray) -> np.ndarray:
        from scipy.stats import norm
        h = X["horizon"].to_numpy()
        mu, sg = self.mu.loc[h].to_numpy(), self.sigma.loc[h].to_numpy()
        z = norm.ppf(np.asarray(self.quantiles))
        q = mu[:, None] + sg[:, None] * z[None, :]
        return np.clip(yhat[:, None] + q * X["scale"].to_numpy()[:, None], 0, None)


def to_long_q(X: pd.DataFrame, model: str, mean: np.ndarray, qmat: np.ndarray,
              quantiles=(0.5, 0.8, 0.9)) -> pd.DataFrame:
    out = to_long(X, model, mean)
    for j, q in enumerate(quantiles):
        out[f"p{int(round(q * 100))}"] = qmat[:, j]
    return out
