"""Cells of notebook 06 — extra checks requested by the second review. Imported by build_notebooks.py.
Runs locally (CPU). Reads the Kaggle artifacts of notebooks 01/03/03b (artifacts/, reports/tables/)."""

INTRO = ("# 06 — Kiểm tra bổ sung theo phản biện\n"
         "Notebook chạy trên máy cá nhân, đọc lại kết quả Kaggle của notebook 01, 03 và 03b. Năm kiểm tra:\n\n"
         "1. **Môi trường chạy:** vì sao XGBoost cho WAPE 16,10% trên Kaggle nhưng 16,22% khi chạy lại trên máy "
         "(phiên bản thư viện, lịch, dữ liệu sạch, cụm K-Means, số luồng).\n"
         "2. **Số cụm K-Means:** WAPE kiểm định chéo (và tập kiểm tra, chỉ để tham khảo) với $k=3$, $k=4$ và không dùng cụm.\n"
         "3. **Phân lớp ngày đột biến:** số mẫu dương so với số (ATM, ngày) đột biến khác nhau; độ hiệu chỉnh xác suất "
         "(ECE, hệ số chặn/độ dốc hiệu chỉnh) trên tập xác thực và tập kiểm tra.\n"
         "4. **Chi phí tính toán:** tách thời gian tinh chỉnh, thời gian fit một mô hình và thời gian suy luận, "
         "đo trên cùng một máy CPU.\n"
         "5. **Phân vị lập kế hoạch của P4:** quét lại $q$ với 5 seed (như ROP), thay vì 2 seed.")

TORCH_FIRST = r'''
# Import torch before pandas: on Windows, loading pandas/pyarrow first breaks torch's DLLs.
import torch
torch.set_num_threads(max(1, __import__("os").cpu_count()))
print("torch", torch.__version__, "| cuda:", torch.cuda.is_available(), "| threads", torch.get_num_threads())
'''

ENV = r'''
import platform, xgboost, joblib
from src.utils.config import find_artifact
from src.forecasting.backtest import Panel, stage_frames, fit_rows
from src.forecasting.clusters import profile_clusters
from src.forecasting.models import (XGBDirect, RidgeDirect, RFDirect, make_course_model, add_static, to_long,
                                    seasonal_naive, dow_mean)
from src.forecasting.metrics import metric_table
from src.forecasting.tuning import grid_search
FC = CFG["forecasting"]; K = FC["n_demand_clusters"]; TRAIN_END = CFG["splits"]["train"]["end"]
# Versions printed by the Kaggle runs (logs of notebooks 03 and 03b, 06-07/12/2026)
KAGGLE = {"python": "3.13.18", "numpy": "2.1.3", "pandas": "2.3.3", "statsmodels": "0.15.0",
          "holidays": "0.107", "scikit-learn": "1.6.1", "xgboost": "3.4.1", "torch": "2.11.0+cu130",
          "hardware": "4 CPU (03) / Tesla T4 GPU (03b)"}
LOCAL = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
         "statsmodels": statsmodels.__version__, "holidays": holidays.__version__,
         "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__, "torch": torch.__version__,
         "hardware": f"{os.cpu_count()} CPU threads, {platform.processor() or platform.machine()}"}
versions = pd.DataFrame({"kaggle": KAGGLE, "local": LOCAL})
versions["same"] = versions["kaggle"] == versions["local"]
display(versions)
'''

ENV_DIFF = r'''
# Inputs: are the cleaned data, the calendar and the clusters identical to the Kaggle artifacts?
kc = pd.read_parquet(find_artifact(P, "nn5_clean.parquet"))
m = df.merge(kc, on=["atm_id", "date"], suffixes=("", "_k"))
kcal = pd.read_parquet(find_artifact(P, "calendar_gb.parquet"))
mc = cal.merge(kcal, on="date", suffixes=("", "_k"))
cal_cols = [c for c in kcal.columns if c != "date"]
cal_diff = {c: int((mc[c].astype(float) != mc[c + "_k"].astype(float)).sum()) for c in cal_cols}
clus_local = profile_clusters(df, TRAIN_END, K, SEED)
clus_kaggle = pd.read_csv(find_artifact(P, "demand_clusters.csv"))
from sklearn.metrics import adjusted_rand_score
cm = clus_local.merge(clus_kaggle[["atm_id", "cluster"]], on="atm_id", suffixes=("", "_k"))
inputs = pd.DataFrame([
    {"check": "clean demand y (max |diff|)", "value": float((m["y"] - m["y_k"]).abs().max()), "rows": len(m)},
    {"check": "calendar cells that differ", "value": sum(cal_diff.values()), "rows": len(mc)},
    {"check": "clusters: ATMs with another label", "value": int((cm["cluster"] != cm["cluster_k"]).sum()), "rows": len(cm)},
    {"check": "clusters: adjusted Rand index", "value": adjusted_rand_score(cm["cluster"], cm["cluster_k"]), "rows": len(cm)}])
display(inputs); print({c: v for c, v in cal_diff.items() if v})
'''

ENV_REFIT = r'''
# Same final XGBoost (notebook 03 hyper-parameters), three local refits -> isolate the cause
b = pd.read_csv(P.tables / "m3_xgb_tuning.csv").iloc[0]
XGB_P = {k: (int(b[k]) if k in ("max_depth", "min_child_weight", "n_estimators") else float(b[k]))
         for k in ("max_depth", "min_child_weight", "subsample", "colsample_bytree", "learning_rate", "n_estimators")}
panel = Panel.from_long(df, cal)
FRAW = stage_frames(panel, CFG)
kfc = pd.read_parquet(find_artifact(P, "forecasts.parquet"))
rows = [{"run": "Kaggle (forecasts.parquet)", "clusters": "Kaggle", "n_jobs": 4,
         "WAPE": metric_table(kfc[kfc["model"] == "xgboost"])["WAPE"].iloc[0], "sec": np.nan}]
kx = kfc[kfc["model"] == "xgboost"].set_index(["atm_id", "origin_date", "horizon"])["mean"]
for clus_name, clus, nj in [("local", clus_local, -1), ("Kaggle", clus_kaggle, -1), ("Kaggle", clus_kaggle, 4)]:
    t = time.time()
    Fk = {k: add_static(FRAW[k], clus, panel.atm_ids) for k in ("trainval", "backtest")}
    mdl = XGBDirect(SEED, use_atm=False, n_jobs=nj, **XGB_P).fit(fit_rows(Fk["trainval"]))
    fc = to_long(Fk["backtest"], "xgboost", mdl.predict(Fk["backtest"]))
    d = (fc.set_index(["atm_id", "origin_date", "horizon"])["mean"] - kx).abs()
    rows.append({"run": "local refit", "clusters": clus_name, "n_jobs": nj if nj > 0 else os.cpu_count(),
                 "WAPE": metric_table(fc)["WAPE"].iloc[0], "max_abs_diff_vs_kaggle": float(d.max()),
                 "sec": round(time.time() - t, 1)})
    print(rows[-1], flush=True)
env_refit = pd.DataFrame(rows)
env_refit.round(4)
'''

KMEANS = r'''
# k for the demand-profile clusters: time-series CV (selection criterion) + test WAPE (information only)
TVF_RAW = FRAW["trainval"]
variants = {"k=3": profile_clusters(df, TRAIN_END, 3, SEED), "k=4": clus_local,
            "no cluster": clus_local.assign(cluster=0)}
krows = []
for name, cl in variants.items():
    t = time.time()
    tvf = add_static(TVF_RAW, cl, panel.atm_ids)
    cv = grid_search(lambda: XGBDirect(SEED, use_atm=False, **XGB_P), [{}], tvf, FC["cv_folds"], "xgboost",
                     verbose=False).iloc[0]
    bt = add_static(FRAW["backtest"], cl, panel.atm_ids)
    mdl = XGBDirect(SEED, use_atm=False, **XGB_P).fit(fit_rows(tvf))
    test = metric_table(to_long(bt, "xgboost", mdl.predict(bt)))["WAPE"].iloc[0]
    krows.append({"variant": name, "cv_wape": cv["cv_wape"], "cv_sd": cv["cv_sd"],
                  **{f"fold_{i}": cv[f"fold_{i}"] for i in range(1, 5)}, "test_wape": test,
                  "sec": round(time.time() - t, 1)})
    print(krows[-1], flush=True)
kmeans_cmp = pd.DataFrame(krows)
kmeans_cmp.round(3)
'''

SPIKE = r'''
# Spike classification: positives are (ATM, origin, horizon) rows, not distinct days
from sklearn import metrics as skm
from sklearn.linear_model import LogisticRegression
from src.forecasting.spike import spike_frame, make_classifiers, fit_classifier, choose_threshold
SP = CFG["spike"]
FS = {k: add_static(FRAW[k], clus_kaggle, panel.atm_ids) for k in ("train", "val_daily", "backtest_daily")}
def labelled(X):
    X = X[X["y_obs"] & (X["scale"] > 0)].reset_index(drop=True)
    D, y = spike_frame(X, SP["ratio"])
    return X, D, y
sets = {s: labelled(FS[k]) for s, k in (("train", "train"), ("validation", "val_daily"), ("test", "backtest_daily"))}
crow = []
for s, (X, D, y) in sets.items():
    pos = X[y == 1]
    pairs = pos.groupby(["atm_id", "target_date"]).size()
    allp = X.groupby(["atm_id", "target_date"]).size()
    crow.append({"set": s, "rows": len(X), "positive_rows": int(y.sum()),
                 "atm_day_pairs": len(allp), "positive_atm_days": len(pairs),
                 "rows_per_positive_atm_day": round(len(pos) / len(pairs), 2),
                 "distinct_target_dates_with_a_spike": pos["target_date"].nunique(),
                 "atm_days_label_disagrees_across_h": int((pos.groupby(["atm_id", "target_date"]).size()
                                                           < allp.loc[pairs.index]).sum())})
spike_counts = pd.DataFrame(crow)
display(spike_counts)
'''

CALIB = r'''
# Calibration of the two best probabilistic classifiers (refit exactly as in notebook 03d)
def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1); idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any())
def cal_slope_intercept(y, p):
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    lr = LogisticRegression(penalty=None, max_iter=1000).fit(z, y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])
clfs = make_classifiers(SEED, SP["svm_rows"])
(_, Dtr, ytr), (_, Dva, yva), (_, Dte, yte) = sets["train"], sets["validation"], sets["test"]
cal_rows, CALP = [], {}
for name in ("logistic_regression", "random_forest"):
    est, max_rows = clfs[name]; t = time.time()
    f = fit_classifier(est, Dtr, ytr, max_rows, SEED)
    for s, D, y in (("validation", Dva, yva), ("test", Dte, yte)):
        p = f.predict_proba(D.to_numpy())[:, 1]; CALP[(name, s)] = (y, p)
        slope, icpt = cal_slope_intercept(y, p)
        cal_rows.append({"model": name, "set": s, "positive_rate": y.mean(), "mean_predicted": p.mean(),
                         "brier": skm.brier_score_loss(y, p), "ece_10bins": ece(y, p),
                         "calibration_slope": slope, "calibration_intercept": icpt,
                         "thr_cost_on_validation": choose_threshold(yva, CALP[(name, "validation")][1],
                                                                    SP["cost_fn"], SP["cost_fp"])["thr_cost"]
                         if s == "test" else np.nan})
    print(f"{name}: {time.time() - t:.0f}s", flush=True)
calib = pd.DataFrame(cal_rows)
calib.round(4)
'''

TIMING = r'''
# Compute cost on ONE machine (this CPU): one final fit on train+validation, inference on the test set.
# Tuning cost is read from the Kaggle tuning tables (column `sec` = all CV folds of one configuration).
tv = fit_rows(add_static(FRAW["trainval"], clus_kaggle, panel.atm_ids))
btw = add_static(FRAW["backtest"], clus_kaggle, panel.atm_ids)
btd = add_static(FRAW["backtest_daily"], clus_kaggle, panel.atm_ids)
best_rf = pd.read_csv(P.tables / "m3_rf_tuning.csv").iloc[0]
vc = {n: pd.read_csv(P.tables / f"m3_validation_curve_{n}.csv").sort_values("cv_wape").iloc[0]
      for n in ("ridge", "knn", "decision_tree", "svr")}
makers = {
    "linear_ols": lambda: make_course_model("linear_ols"),
    "ridge": lambda: RidgeDirect(float(vc["ridge"]["alpha"])),
    "knn": lambda: make_course_model("knn", SEED, k=int(vc["knn"]["k"])),
    "decision_tree": lambda: make_course_model("decision_tree", SEED, max_depth=int(vc["decision_tree"]["max_depth"])),
    "svr": lambda: make_course_model("svr", SEED, C=float(vc["svr"]["C"])),
    "random_forest": lambda: RFDirect(SEED, max_features=float(best_rf["max_features"]),
                                      min_samples_leaf=int(best_rf["min_samples_leaf"])),
    "xgboost": lambda: XGBDirect(SEED, use_atm=False, **XGB_P)}
tune_tab = {"ridge": "m3_validation_curve_ridge.csv", "knn": "m3_validation_curve_knn.csv",
            "decision_tree": "m3_validation_curve_decision_tree.csv", "svr": "m3_validation_curve_svr.csv",
            "random_forest": "m3_rf_tuning.csv", "xgboost": "m3_xgb_tuning.csv"}
trows = []
for name, mk in makers.items():
    t = time.time(); mdl = mk().fit(tv); fit_s = time.time() - t
    t = time.time(); mdl.predict(btw); inf_w = time.time() - t
    t = time.time(); mdl.predict(btd); inf_d = time.time() - t
    tt = pd.read_csv(P.tables / tune_tab[name]) if name in tune_tab else None
    trows.append({"model": name, "tuning_configs": 0 if tt is None else len(tt),
                  "tuning_fits": 0 if tt is None else 4 * len(tt),
                  "tuning_sec_kaggle_cpu": 0.0 if tt is None else float(tt["sec"].sum()),
                  "fit_rows": len(tv), "fit_sec_local": round(fit_s, 2),
                  "predict_sec_test_weekly": round(inf_w, 3), "predict_sec_test_daily": round(inf_d, 3),
                  "test_rows_daily": len(btd)})
    print(trows[-1], flush=True)
'''

TIMING_DL = r'''
# Deep learning on the same CPU: time per epoch over 2 epochs (one seed), extrapolated to the refit
# epochs used on Kaggle; inference of the full model on the test windows.
from src.forecasting.deep import windows_for_frame, DeepEnsemble
DL = dict(CFG["forecasting"]["deep"])
dl_tune = pd.read_csv(P.tables / "m3b_dl_tuning.csv")
EPOCHS = dl_tune.groupby("model")["best_epoch"].median().astype(int).to_dict()
W = {k: windows_for_frame(panel, FRAW[k])[0] for k in ("trainval", "backtest", "backtest_daily")}
KW = dict(patience=DL["patience"], batch=DL["batch_size"], lr=DL["lr"], weight_decay=DL["weight_decay"],
          hidden=DL["hidden"])
N_EP = 2
for kind in DL["models"]:
    t = time.time()
    ens = DeepEnsemble(kind, len(panel.atm_ids), n_seeds=1, seed=SEED, epochs=N_EP, **KW).fit(W["trainval"])
    per_epoch = (time.time() - t) / N_EP
    t = time.time(); ens.predict(W["backtest"]); inf_w = time.time() - t
    t = time.time(); ens.predict(W["backtest_daily"]); inf_d = time.time() - t
    g = dl_tune[dl_tune["model"] == kind]
    trows.append({"model": kind, "tuning_configs": 1, "tuning_fits": len(g),
                  "tuning_sec_kaggle_gpu": float(g["sec"].sum()), "fit_rows": len(W["trainval"].mask),
                  "sec_per_epoch_local": round(per_epoch, 2), "refit_epochs": EPOCHS[kind],
                  "fit_sec_local": round(per_epoch * EPOCHS[kind], 1),
                  "predict_sec_test_weekly": round(inf_w, 3), "predict_sec_test_daily": round(inf_d, 3),
                  "test_rows_daily": len(W["backtest_daily"].mask)})
    print(trows[-1], flush=True)
timing = pd.DataFrame(trows)
timing
'''

QCHECK_PREP = r'''
from src.simulation.experiment import tuning_window, tuning_cfg
PT = CFG["policy_tuning"]
d_t, o_t = tuning_window(fd, CFG)
PT["p4_seeds"] = PT["rop_seeds"]          # 5 seeds, same as the ROP grid search
print("tuning window", d_t[0].date(), "..", d_t[-1].date(), "| seeds", seeds[:PT["p4_seeds"]])
'''

QCHECK_EXTRA = r'''
q_seed = res_qt.pivot_table(index="q", columns="seed", values="total_cost")
q_kaggle = pd.read_csv(P.tables / "m4_q_tuning.csv").set_index("q")["total_cost"]
q5 = pd.DataFrame({"cost_5seeds_mean": q_seed.mean(1), "cost_5seeds_sd": q_seed.std(1),
                   "cost_local_first2": q_seed.iloc[:, :2].mean(1), "cost_kaggle_2seeds": q_kaggle,
                   "rank_5seeds": q_seed.mean(1).rank().astype(int),
                   "seeds_where_q_best": (q_seed.eq(q_seed.min(0), axis=1)).sum(1)})
q5["service_level_%"] = q_tune["service_level_%"]
q5["idle_cash"] = q_tune["avg_idle_cash_network"]
best = q5["cost_5seeds_mean"].idxmin()
d09 = q_seed.sub(q_seed.loc[0.9], axis=1)            # paired by seed: cost(q) - cost(0.9)
q5["paired_diff_vs_0.9_mean"] = d09.mean(1); q5["paired_diff_vs_0.9_min"] = d09.min(1)
print("best q (5 seeds) =", best)
q5.round(2)
'''

SAVE = r'''
T = P.tables
for name, tab in {"m6_env_versions": versions.reset_index().rename(columns={"index": "item"}),
                  "m6_env_inputs": inputs, "m6_env_refit": env_refit, "m6_kmeans_downstream": kmeans_cmp,
                  "m6_spike_counts": spike_counts, "m6_spike_calibration": calib, "m6_compute_cost": timing,
                  "m6_p4_q_5seeds": q5.reset_index(), "m6_p4_q_5seeds_by_seed": q_seed.reset_index()}.items():
    tab.to_csv(T / f"{name}.csv", index=False)
print(sorted(p.name for p in T.glob("m6_*.csv")))
'''


def _save(**tabs):
    """Small cell that writes a section's tables at once, so a later failure cannot lose them."""
    lines = [f'{expr}.to_csv(P.tables / "{name}.csv", index=False)' for name, expr in tabs.items()]
    return "\n".join(lines + [f'print("saved:", {sorted(tabs)!r})'])


MODELS_LINE = 'models = joblib.load(find_artifact(P, "models_m3.pkl"))["holdout_models"]\n'


def make_nb06(setup: str, load: str, summary: str, deps: str, inputs: str, q_check: str):
    # The q check does not use the frozen forecasting models; the Kaggle pickle of them
    # ("models_m3.pkl") cannot be unpickled by XGBoost on Windows ("input stream corrupted").
    assert inputs.count(MODELS_LINE) == 1
    inputs = inputs.replace(MODELS_LINE, "models = None   # not needed for the q check\n")
    return [
        ("md", INTRO), ("code", TORCH_FIRST), ("code", setup), ("code", load),
        ("md", "## 1. Môi trường chạy: Kaggle và máy cá nhân"), ("code", ENV), ("code", ENV_DIFF), ("code", ENV_REFIT),
        ("code", _save(m6_env_versions='versions.reset_index().rename(columns={"index": "item"})', m6_env_inputs="inputs", m6_env_refit="env_refit")),
        ("md", "## 2. Số cụm K-Means: ảnh hưởng tới WAPE"), ("code", KMEANS), ("code", _save(m6_kmeans_downstream="kmeans_cmp")),
        ("md", "## 3. Phân lớp ngày đột biến: đếm mẫu dương và độ hiệu chỉnh xác suất"), ("code", SPIKE), ("code", CALIB),
        ("code", _save(m6_spike_counts="spike_counts", m6_spike_calibration="calib")),
        ("md", "## 4. Chi phí tính toán: tinh chỉnh, fit một mô hình, suy luận"), ("code", TIMING), ("code", TIMING_DL), ("code", _save(m6_compute_cost="timing")),
        ("md", "## 5. Phân vị lập kế hoạch $q$ của P4 với 5 seed"), ("code", deps), ("code", inputs),
        ("code", QCHECK_PREP), ("code", q_check), ("code", QCHECK_EXTRA),
        ("md", "## 6. Lưu bảng"), ("code", SAVE), ("code", summary),
    ]
