"""Cells of notebook 03c — model assessment & course diagnostics. Imported by build_notebooks.py."""

TESTS = r"""
import subprocess
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                    *[str(CODE_ROOT / "tests" / f) for f in ("test_imputation.py", "test_prepare.py",
                                                             "test_leakage.py", "test_metrics.py")]],
                   capture_output=True, text=True, cwd=str(CODE_ROOT))
print(r.stdout[-300:]); assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
"""

FRAMES = r"""
import matplotlib.pyplot as plt
from src.forecasting.backtest import Panel, stage_frames, fit_rows
from src.forecasting.clusters import profile_clusters, profile_matrix
from src.forecasting.models import (RidgeDirect, RFDirect, XGBDirect, make_course_model, add_static, to_long)
from src.forecasting.metrics import metric_table
from src.forecasting.tuning import cv_score
FC = CFG["forecasting"]; FOLDS = FC["cv_folds"]
SMOKE = bool(os.environ.get("ATM_SMOKE"))
if SMOKE:
    FOLDS = FOLDS[-1:]; print("SMOKE MODE")
panel = Panel.from_long(df, cal)
clusters = profile_clusters(df, CFG["splits"]["train"]["end"], FC["n_demand_clusters"], SEED)
F = {k: add_static(v, clusters, panel.atm_ids) for k, v in stage_frames(panel, CFG).items()}
TVF, TR, VAD = F["trainval"], fit_rows(F["train"]), F["val_daily"]
XGB_DEFAULT = dict(max_depth=8, min_child_weight=50, n_estimators=400, learning_rate=0.05,
                   subsample=0.85, colsample_bytree=0.8)
print({k: len(v) for k, v in F.items()})
"""

KMEANS = r"""
# K-Means (unsupervised, Slide1): choose k by elbow (inertia) and silhouette on train-period profiles
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
Z = StandardScaler().fit_transform(profile_matrix(df, CFG["splits"]["train"]["end"]))
km_tab = []
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(Z)
    km_tab.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(Z, km.labels_)})
km_tab = pd.DataFrame(km_tab)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
ax[0].plot(km_tab["k"], km_tab["inertia"], "o-"); ax[0].set(title="Elbow (inertia)", xlabel="k")
ax[1].plot(km_tab["k"], km_tab["silhouette"], "o-"); ax[1].set(title="Silhouette", xlabel="k")
for a in ax: a.axvline(FC["n_demand_clusters"], ls=":", c="grey")
fig.tight_layout(); fig.savefig(P.figures / "m3c_kmeans_k.png", dpi=130); plt.show()
km_tab.round(3)
"""

GD = r"""
# Gradient descent from scratch (Slide2) vs the closed-form least-squares solution.
# Linear regression on the standardised design (same features as Ridge), MSE loss.
from src.forecasting.models import _design
from src.forecasting.features import feature_columns
sub = TR.sample(50000, random_state=SEED)
D = _design(sub, feature_columns(sub)); cols = list(D.columns)
mu, sd = D.mean(), D.std().replace(0, 1)
Xs = ((D - mu) / sd).to_numpy(); Xb = np.c_[np.ones(len(Xs)), Xs]; y = sub["y_target_norm"].to_numpy()
theta_cf, *_ = np.linalg.lstsq(Xb, y, rcond=None)                  # normal equations / least squares
def gradient_descent(X, y, lr, iters=600, lam=0.0):
    th = np.zeros(X.shape[1]); hist = []
    for _ in range(iters):
        r = X @ th - y
        hist.append(0.5 * np.mean(r ** 2) + 0.5 * lam * np.sum(th[1:] ** 2))
        g = X.T @ r / len(y); g[1:] += lam * th[1:]                # no penalty on the intercept
        th -= lr * g                                              # simultaneous update of all parameters
    return th, np.array(hist)
runs = {lr: gradient_descent(Xb, y, lr) for lr in (0.003, 0.03, 0.3)}
fig, ax = plt.subplots(figsize=(7, 3.8))
for lr, (_, h) in runs.items():
    ax.plot(h, label=f"learning rate {lr}")
ax.axhline(0.5 * np.mean((Xb @ theta_cf - y) ** 2), ls="--", c="k", label="closed form")
ax.set(yscale="log", xlabel="iteration", ylabel="J(θ) = MSE/2", title="Gradient descent convergence")
ax.legend(); fig.tight_layout(); fig.savefig(P.figures / "m3c_gradient_descent.png", dpi=130); plt.show()
Dv = ((_design(VAD, feature_columns(VAD))[cols] - mu) / sd).to_numpy(); Dvb = np.c_[np.ones(len(Dv)), Dv]
gd_tab = []
for name, th in [("closed_form", theta_cf)] + [(f"gd_lr_{lr}", r[0]) for lr, r in runs.items()]:
    pred = np.clip(Dvb @ th, 0, None) * VAD["scale"].to_numpy()
    gd_tab.append({"solver": name, "val_WAPE": metric_table(to_long(VAD, name, pred))["WAPE"].iloc[0],
                   "max_abs_coef_diff_vs_closed_form": float(np.abs(th - theta_cf).max())})
gd_tab = pd.DataFrame(gd_tab); gd_tab.round(4)
"""

LEARNING = r"""
# Learning curves (Model-assessment): error vs training-set size, train (in-sample) vs validation.
# Validation = the validation split (daily origins); test/holdout untouched.
fracs = [0.05, 0.1, 0.25, 0.5, 1.0] if not SMOKE else [0.1, 1.0]
models_lc = {"ridge": lambda: RidgeDirect(1.0),
             "knn": lambda: make_course_model("knn", SEED, k=40),
             "decision_tree": lambda: make_course_model("decision_tree", SEED, max_depth=12),
             "random_forest": lambda: RFDirect(SEED, n_estimators=100, max_samples=0.3),
             "xgboost": lambda: XGBDirect(SEED, use_atm=False, **XGB_DEFAULT)}
lc = []
for name, mk in models_lc.items():
    for fr in fracs:
        tr_sub = TR.sample(frac=fr, random_state=SEED)
        m = mk().fit(tr_sub)
        ins = tr_sub.sample(min(20000, len(tr_sub)), random_state=SEED)
        lc.append({"model": name, "frac": fr, "n_train": len(tr_sub),
                   "train_WAPE": metric_table(to_long(ins, name, m.predict(ins)))["WAPE"].iloc[0],
                   "val_WAPE": metric_table(to_long(VAD, name, m.predict(VAD)))["WAPE"].iloc[0]})
    print(name, "done", flush=True)
lc = pd.DataFrame(lc)
fig, axes = plt.subplots(1, len(models_lc), figsize=(4 * len(models_lc), 3.6), sharey=True)
for ax, (name, g) in zip(axes, lc.groupby("model", sort=False)):
    ax.plot(g["n_train"], g["train_WAPE"], "o-", label="train")
    ax.plot(g["n_train"], g["val_WAPE"], "o-", label="validation")
    ax.set(xscale="log", title=name, xlabel="training rows"); ax.legend(fontsize=8)
axes[0].set_ylabel("WAPE %")
fig.tight_layout(); fig.savefig(P.figures / "m3c_learning_curves.png", dpi=130); plt.show()
lc.pivot(index="frac", columns="model", values="val_WAPE").round(2)
"""

ABLATION = r"""
# Feature-group ablation: retrain XGBoost without each group, score by time-series CV.
# (Replaces conclusions drawn from SHAP alone; same-weekday lag sdw_1 duplicates lag_o{7-h}.)
groups = {"full": (),
          "no_christmas": ("days_to_christmas", "days_since_christmas"),
          "no_holidays_all": ("days_to_christmas", "days_since_christmas", "is_holiday_gb",
                              "days_to_holiday", "days_from_holiday"),
          "no_recent_lags": ("lag_o",),
          "no_same_weekday_lags": ("sdw_",),
          "no_rolling": ("rmean_", "rstd_", "rmed_"),
          "no_calendar_month": ("day_of_month", "month"),
          "no_atm_identity": ("cluster_",)}
abl = []
for gname, drop in groups.items():
    r = cv_score(lambda: XGBDirect(SEED, use_atm=gname != "no_atm_identity", drop_prefixes=drop, **XGB_DEFAULT),
                 TVF, FOLDS, gname)
    abl.append({"feature_set": gname, **r}); print(gname, round(r["cv_wape"], 2), flush=True)
abl = pd.DataFrame(abl)
abl["delta_vs_full"] = abl["cv_wape"] - abl.loc[abl["feature_set"] == "full", "cv_wape"].iloc[0]
abl.round(3)
"""

OFFSET = r"""
# Calendar alignment check (config data.date_offset_days): XGBoost CV WAPE with the raw NN5
# timestamps (offset 0) vs shifted +1 day. Holiday/Christmas features are the only inputs that
# change, so fold 1 (Christmas 1996) is the informative one.
from src.data.nn5_loader import read_tsf, impute_past_only
from src.data.prepare import calendar_frame
import copy
off_tab = []
for off in (0, 1):
    cfg_o = copy.deepcopy(CFG)
    shift = pd.Timedelta(days=off - CFG["data"]["date_offset_days"])
    for sp in cfg_o["splits"].values():
        sp["start"] = str((pd.Timestamp(sp["start"]) + shift).date()); sp["end"] = str((pd.Timestamp(sp["end"]) + shift).date())
    folds_o = [{**f, "start": str((pd.Timestamp(f["start"]) + shift).date()), "end": str((pd.Timestamp(f["end"]) + shift).date())}
               for f in FOLDS]
    d_o = impute_past_only(read_tsf(P.raw_file, off), zeros_as_missing=CFG["data"]["zeros_as_missing"])
    c_o = calendar_frame(str(d_o["date"].min().date()), str((d_o["date"].max() + pd.Timedelta(days=14)).date()))
    p_o = Panel.from_long(d_o, c_o)
    F_o = add_static(stage_frames(p_o, cfg_o)["trainval"], clusters, p_o.atm_ids)
    r = cv_score(lambda: XGBDirect(SEED, use_atm=False, **XGB_DEFAULT), F_o, folds_o, f"offset{off}")
    off_tab.append({"date_offset_days": off, **r})
off_tab = pd.DataFrame(off_tab); off_tab.round(3)
"""

RESID = r"""
# Residual diagnostics of the final XGBoost (needs notebook 03 output attached):
# normalised residuals vs the Gaussian assumption used by the probabilistic (MLE) model.
from scipy import stats as st
from src.utils.config import find_artifact
try:
    fcd = pd.read_parquet(find_artifact(P, "forecasts_backtest_daily.parquet"))
    x = fcd[(fcd["model"] == "xgboost") & fcd["y_obs"]]
    r = (x["y_target"] - x["mean"]) / x.groupby("atm_id")["y_target"].transform("mean")
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
    ax[0].hist(r.clip(-1.5, 1.5), bins=80, density=True); ax[0].set(title="Normalised residuals")
    st.probplot(r.sample(5000, random_state=SEED), dist="norm", plot=ax[1]); ax[1].set(title="Normal Q-Q")
    ax[2].scatter(x["mean"], x["y_target"] - x["mean"], s=2, alpha=0.2)
    ax[2].axhline(0, c="k", lw=0.8); ax[2].set(title="Residual vs fitted", xlabel="forecast", ylabel="residual")
    fig.tight_layout(); fig.savefig(P.figures / "m3c_residual_diagnostics.png", dpi=130); plt.show()
    resid_stats = pd.Series({"mean": r.mean(), "sd": r.std(), "skew": st.skew(r), "excess_kurtosis": st.kurtosis(r),
                             "share_|r|>3sd": float((np.abs(r - r.mean()) > 3 * r.std()).mean())}).round(4)
    display(resid_stats)
except FileNotFoundError as e:
    resid_stats = pd.Series(dtype=float); print("notebook 03 output not attached:", e)
"""

SAVE = r"""
T = P.tables
km_tab.to_csv(T / "m3c_kmeans_k.csv", index=False)
gd_tab.to_csv(T / "m3c_gradient_descent.csv", index=False)
lc.to_csv(T / "m3c_learning_curves.csv", index=False)
abl.to_csv(T / "m3c_feature_ablation.csv", index=False)
off_tab.to_csv(T / "m3c_date_offset_check.csv", index=False)
if len(resid_stats): resid_stats.to_csv(T / "m3c_residual_stats.csv")
"""


def make_nb03c(SETUP: str, LOAD: str, SUMMARY: str) -> list:
    return [
        ("md", "# 03c — Model assessment & course diagnostics\n"
               "Các phân tích chuẩn của môn học (slide *Đánh giá mô hình*, Slide1, Slide2), **chỉ dùng train + validation**:\n"
               "1. K-Means: chọn k bằng elbow & silhouette.\n"
               "2. Gradient descent tự cài so với nghiệm đóng (hồi quy tuyến tính).\n"
               "3. Learning curves: sai số theo kích thước tập huấn luyện (train vs validation) → bias–variance.\n"
               "4. Ablation nhóm feature bằng time-series CV.\n"
               "5. Kiểm tra căn lịch (date offset 0 vs +1).\n"
               "6. Chẩn đoán phần dư (so với giả định Gaussian của mô hình xác suất)."),
        ("code", SETUP), ("code", LOAD), ("code", TESTS), ("code", FRAMES),
        ("md", "## 1. K-Means: choosing k"), ("code", KMEANS),
        ("md", "## 2. Gradient descent from scratch vs closed form"), ("code", GD),
        ("md", "## 3. Learning curves (bias–variance)"), ("code", LEARNING),
        ("md", "## 4. Feature-group ablation (time-series CV)"), ("code", ABLATION),
        ("md", "## 5. Calendar alignment check"), ("code", OFFSET),
        ("md", "## 6. Residual diagnostics"), ("code", RESID),
        ("md", "## 7. Save"), ("code", SAVE), ("code", SUMMARY),
    ]
