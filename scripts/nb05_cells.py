"""Cells of notebook 05 — generalisation checks. Imported by build_notebooks.py."""

INTRO = ("# 05 — Khả năng tổng quát hóa\n"
         "Hai kiểm tra, thêm sau phản biện “chưa chứng minh được khả năng tổng quát hóa”:\n\n"
         "1. **ATM chưa thấy (NN5, leave-ATM-out):** chia 111 ATM thành 5 nhóm; mỗi lần huấn luyện XGBoost "
         "trên 4 nhóm (giai đoạn train + validation) và dự báo nhóm còn lại trên tập kiểm tra. So với mô hình "
         "đã thấy mọi ATM.\n"
         "2. **Bộ dữ liệu độc lập:** tệp `kaggle_partners_2015_2016.csv` của cuộc thi Tinkoff ATM Competition "
         "(Kaggle, https://www.kaggle.com/competitions/tinkoffatm). Theo trang mô tả dữ liệu, đây là **giao dịch tại "
         "các điểm đối tác của ngân hàng ở gần ATM** (Nga, 2015), không phải lượng tiền rút tại ATM; thang đo giá trị "
         "không được mô tả nên chỉ dùng độ đo không phụ thuộc thang đo (WAPE, độ phủ). So mô hình NN5 dùng thẳng "
         "(zero-shot) với mô hình huấn luyện lại trên dữ liệu Nga và các mô hình cơ sở.\n\n"
         "XGBoost huấn luyện lại dùng nguyên siêu tham số của notebook 03 (chọn bằng kiểm định chéo trên NN5); "
         "thêm một phiên bản tinh chỉnh lại bằng 28 ngày xác thực của dữ liệu Nga. "
         "Tập kiểm tra của mỗi bộ dữ liệu không dùng để huấn luyện hay chọn tham số.")

TESTS = r'''
import subprocess
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                    *[str(CODE_ROOT / "tests" / f) for f in ("test_generalization.py", "test_leakage.py")]],
                   capture_output=True, text=True, cwd=str(CODE_ROOT))
print(r.stdout[-300:]); assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
'''

SETUP_MODELS = r'''
import matplotlib.pyplot as plt
from src.data.prepare import calendar_frame
from src.forecasting.backtest import Panel, stage_frames, fit_rows, christmas_mask
from src.forecasting.clusters import fit_profile_kmeans, assign_profile_clusters
from src.forecasting.models import (seasonal_naive, dow_mean, RidgeDirect, XGBDirect, ConformalResiduals,
                                    add_static, to_long, to_long_q)
from src.forecasting.metrics import metric_table, quantile_table, bootstrap_wape_diff, sign_flip_test, holm
from src.forecasting.generalization import atm_folds, find_external_file, load_external, external_cfg
FC = CFG["forecasting"]; GEN = CFG["generalization"]; QS = FC["quantiles"]; K = FC["n_demand_clusters"]
TRAIN_END = CFG["splits"]["train"]["end"]

def read_table(name):
    for c in [P.tables / name, CODE_ROOT / "reports" / "tables" / name]:
        if c.exists():
            return pd.read_csv(c)
    return pd.read_csv(sorted(Path("/kaggle/input").rglob(name))[0])

b = read_table("m3_xgb_tuning.csv").iloc[0]          # best CV configuration of notebook 03
assert not bool(b["use_atm"]), "final model must not use the ATM id (else unseen ATMs are impossible)"
XGB_P = {k: (int(b[k]) if k in ("max_depth", "min_child_weight", "n_estimators") else float(b[k]))
         for k in ("max_depth", "min_child_weight", "subsample", "colsample_bytree", "learning_rate", "n_estimators")}
RIDGE_ALPHA = float(read_table("m3_validation_curve_ridge.csv").sort_values("cv_wape").iloc[0]["alpha"])
make_xgb = lambda: XGBDirect(SEED, use_atm=False, **XGB_P)
print("XGB", XGB_P, "| ridge alpha", RIDGE_ALPHA)
'''

NN5_SEEN = r'''
# Reference: the final model of notebook 03 (fitted on ALL 111 ATMs, train + validation)
t = time.time()
panel = Panel.from_long(df, cal)
FRAW = stage_frames(panel, CFG)
clus_all, KM_ALL = fit_profile_kmeans(df, TRAIN_END, K, SEED)
F = {k: add_static(v, clus_all, panel.atm_ids) for k, v in FRAW.items()}
xgb_all = make_xgb().fit(fit_rows(F["trainval"]))
bt = F["backtest"]
fc_nn5 = [to_long(bt, "xgb_seen", xgb_all.predict(bt)), to_long(bt, "dow_mean_8w", dow_mean(bt)),
          to_long(bt, "seasonal_naive", seasonal_naive(bt))]
print(metric_table(fc_nn5[0])[["model", "WAPE"]].round(2).to_string(index=False), f"({time.time() - t:.0f}s)")
'''

NN5_UNSEEN = r'''
# Leave-ATM-out: held-out ATMs contribute NO training rows; their cluster comes from their own
# train-period profile and centroids fitted on the training ATMs only.
FOLDS = atm_folds(panel.atm_ids, GEN["n_atm_folds"], SEED)
fold_of = {a: i for i, f in enumerate(FOLDS, 1) for a in f}
for i, test_ids in enumerate(FOLDS, 1):
    t = time.time()
    tr_df, te_df = df[~df["atm_id"].isin(test_ids)], df[df["atm_id"].isin(test_ids)]
    cl_tr, km = fit_profile_kmeans(tr_df, TRAIN_END, K, SEED)
    cl = pd.concat([cl_tr, assign_profile_clusters(te_df, TRAIN_END, km)], ignore_index=True)
    tv = fit_rows(add_static(FRAW["trainval"], cl, panel.atm_ids))
    tv = tv[~tv["atm_id"].isin(test_ids)]
    assert not set(tv["atm_id"]) & set(test_ids)
    m = make_xgb().fit(tv)
    bti = add_static(FRAW["backtest"], cl, panel.atm_ids)
    bti = bti[bti["atm_id"].isin(test_ids)]
    fc_nn5.append(to_long(bti, "xgb_unseen", m.predict(bti)))
    print(f"fold {i}: {len(test_ids)} held-out ATMs, {len(tv):,} training rows ({time.time() - t:.0f}s)", flush=True)
FCN = pd.concat(fc_nn5, ignore_index=True)
FCN["fold"] = FCN["atm_id"].map(fold_of)
xmas = christmas_mask(FCN, CFG)
un_overall = pd.concat([metric_table(FCN).assign(view="all_111"),
                        metric_table(FCN[~xmas]).assign(view="ex_christmas")], ignore_index=True)
un_fold = metric_table(FCN[FCN["model"].isin(["xgb_seen", "xgb_unseen"])], by=["fold"])
un_fold = un_fold.pivot(index="fold", columns="model", values="WAPE").reset_index()
un_fold["n_atm"] = un_fold["fold"].map(lambda i: len(FOLDS[i - 1]))
un_fold["diff"] = un_fold["xgb_unseen"] - un_fold["xgb_seen"]
display(un_overall.pivot(index="model", columns="view", values="WAPE").round(2))
display(un_fold.round(2))
'''

EXT_LOAD = r'''
EXT = GEN["external"]
ext_path = find_external_file(EXT["file"], CODE_ROOT)
edf, ecov = load_external(ext_path, EXT["start"], EXT["end"], EXT["min_coverage"],
                          CFG["data"]["imputation"]["max_lookback_weeks"])
ECFG = external_cfg(CFG, EXT)
ecal = calendar_frame(EXT["start"], str((pd.Timestamp(EXT["end"]) + pd.Timedelta(days=14)).date()),
                      country=EXT["country"], subdiv=None)
E_TRAIN_END = EXT["splits"]["train"]["end"]
epanel = Panel.from_long(edf, ecal)
EFRAW = stage_frames(epanel, ECFG)
# descriptive facts (analysis window = train + validation, like NN5)
win = edf[edf["date"] <= pd.Timestamp(EXT["splits"]["validation"]["end"])]
per = win.groupby("atm_id")["y"].agg(["mean", "std"])
facts = pd.DataFrame([{
    "dataset": "external_RU_2015", "atm_in_file": len(ecov), "atm_kept": int(ecov["kept"].sum()),
    "days": edf["date"].nunique(), "start": EXT["start"], "end": EXT["end"],
    "missing_rate_%": 100 * edf["is_imputed"].mean(),
    "cv_min": (per["std"] / per["mean"]).min(), "cv_median": (per["std"] / per["mean"]).median(),
    "cv_max": (per["std"] / per["mean"]).max(),
    "train_days": len(pd.date_range(EXT["splits"]["train"]["start"], E_TRAIN_END)),
    "test_days": len(pd.date_range(EXT["splits"]["test_backtest"]["start"], EXT["splits"]["test_backtest"]["end"])),
    "holidays_in_test": int(ecal.set_index("date").loc[EXT["splits"]["test_backtest"]["start"]:EXT["splits"]["test_backtest"]["end"], "is_holiday_gb"].sum())}])
nn5win = df[df["date"] <= pd.Timestamp(CFG["splits"]["validation"]["end"])]
def dow_profile(d):
    rel = d["y"] / d.groupby("atm_id")["y"].transform("mean")
    return rel.groupby(d["date"].dt.dayofweek).mean()
dow = pd.DataFrame({"NN5_UK_1996_97": dow_profile(nn5win), "external_RU_2015": dow_profile(win)})
dow.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
display(facts.T); display(dow.round(3))
'''

EXT_MODELS = r'''
# zero-shot: NN5 model + NN5 centroids, applied unchanged (features use the RU calendar)
cl_zs = assign_profile_clusters(edf, E_TRAIN_END, KM_ALL)
# retrained: same pipeline and hyper-parameters, fitted on the external train+validation period
cl_own, _ = fit_profile_kmeans(edf, E_TRAIN_END, K, SEED)
EZ = {k: add_static(v, cl_zs, epanel.atm_ids) for k, v in EFRAW.items()}
# a few ATMs have no record on the first days of 2015 (nothing in the past to impute from):
# the earliest training rows then lack sdw_8 -> dropped (51 rows; test rows are complete)
from src.forecasting.features import feature_columns
def fit_ext(X):
    X = fit_rows(X)
    keep = X[feature_columns(X)].notna().all(axis=1)
    print(f"dropped {int((~keep).sum())} rows with missing lag features")
    return X[keep].reset_index(drop=True)
EO = {k: add_static(v, cl_own, epanel.atm_ids) for k, v in EFRAW.items()}
xgb_ru = make_xgb().fit(fit_ext(EO["trainval"]))
ridge_ru = RidgeDirect(RIDGE_ALPHA).fit(fit_ext(EO["trainval"]))
print("external training rows:", len(fit_ext(EO["trainval"])))
for v in ("backtest", "backtest_daily"):
    assert EO[v][feature_columns(EO[v])].notna().all().all()
fc_ext = []
for view in ("backtest", "backtest_daily"):
    Xz, Xo = EZ[view], EO[view]
    fc_ext += [to_long(Xo, "seasonal_naive", seasonal_naive(Xo)).assign(origins=view),
               to_long(Xo, "dow_mean_8w", dow_mean(Xo)).assign(origins=view),
               to_long(Xo, "ridge_retrained", ridge_ru.predict(Xo)).assign(origins=view),
               to_long(Xz, "xgb_zero_shot", xgb_all.predict(Xz)).assign(origins=view),
               to_long(Xo, "xgb_retrained", xgb_ru.predict(Xo)).assign(origins=view)]
FCE = pd.concat(fc_ext, ignore_index=True)
ext_overall = metric_table(FCE, by=["origins"])
display(ext_overall.pivot(index="model", columns="origins", values="WAPE").round(2))
'''

EXT_RETUNE = r'''
# Fairness check: re-tune XGBoost on the EXTERNAL validation window only (28 days, daily origins),
# same random-search space as notebook 03 (ATM id off), then refit on train+validation.
from src.forecasting.tuning import grid_search, random_grid
space = {k: v for k, v in FC["xgb_search"]["space"].items() if k != "use_atm"}
efold = [{"name": "ext_validation", **EXT["splits"]["validation"]}]
ext_tune = grid_search(lambda **g: XGBDirect(SEED, use_atm=False, **g), random_grid(space, FC["xgb_search"]["n_trials"], SEED),
                       EO["trainval"], efold, "xgboost")
eb = ext_tune.iloc[0]
XGB_E = {k: (int(eb[k]) if k in ("max_depth", "min_child_weight", "n_estimators") else float(eb[k])) for k in space}
xgb_rt = XGBDirect(SEED, use_atm=False, **XGB_E).fit(fit_ext(EO["trainval"]))
print("re-tuned", XGB_E)
FCE = pd.concat([FCE] + [to_long(EO[v], "xgb_retuned", xgb_rt.predict(EO[v])).assign(origins=v)
                         for v in ("backtest", "backtest_daily")], ignore_index=True)
ext_overall = metric_table(FCE, by=["origins"])
display(ext_overall.pivot(index="model", columns="origins", values="WAPE").round(2))
'''

EXT_QUANTILE = r'''
# Conformal P50/P80/P90 on daily origins: (a) NN5 calibration table reused as is,
# (b) recalibrated on the external validation period. NN5 reference = same procedure on NN5.
xp_tr = make_xgb().fit(fit_rows(F["train"]))
conf_nn5 = ConformalResiduals(QS).fit(F["val_daily"], xp_tr.predict(F["val_daily"]))
xr_tr = make_xgb().fit(fit_ext(EO["train"]))
conf_ru = ConformalResiduals(QS).fit(EO["val_daily"], xr_tr.predict(EO["val_daily"]))
Xn, Xz, Xo = F["backtest_daily"], EZ["backtest_daily"], EO["backtest_daily"]
pn, pz, po = xgb_all.predict(Xn), xgb_all.predict(Xz), xgb_ru.predict(Xo)
fq = pd.concat([to_long_q(Xn, "NN5_conformal", pn, conf_nn5.predict(Xn, pn)),
                to_long_q(Xz, "ext_zero_shot_NN5_table", pz, conf_nn5.predict(Xz, pz)),
                to_long_q(Xo, "ext_retrained_recalibrated", po, conf_ru.predict(Xo, po))], ignore_index=True)
ext_q = quantile_table(fq)
display(ext_q.round(3))
'''

TESTS_STAT = r'''
# Paired tests over forecast origins (weekly, 12 per dataset); Holm within each family
B = CFG["backtest"]["bootstrap_reps"]
def compare(fc, pairs, family):
    rows = []
    for a, b_ in pairs:
        bs, sf = bootstrap_wape_diff(fc, a, b_, B, SEED), sign_flip_test(fc, a, b_)
        rows.append({"family": family, **bs, "p_signflip": sf["p_value"], "origins_a_better": sf["origins_a_better"]})
    out = pd.DataFrame(rows)
    out["p_holm_bootstrap"] = holm(out["p_value"]); out["p_holm_signflip"] = holm(out["p_signflip"])
    return out
fcw = FCE[FCE["origins"] == "backtest"]
tests = pd.concat([
    compare(FCN, [("xgb_unseen", "xgb_seen"), ("xgb_unseen", "dow_mean_8w")], "nn5_unseen_atm"),
    compare(fcw, [("xgb_zero_shot", "dow_mean_8w"), ("xgb_retrained", "dow_mean_8w"),
                  ("xgb_zero_shot", "xgb_retrained"), ("xgb_retrained", "ridge_retrained"),
                  ("xgb_retuned", "dow_mean_8w"), ("xgb_retuned", "ridge_retrained")], "external_RU")],
    ignore_index=True)
display(tests.round(4))
'''

FIGS = r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
dow.set_axis(["T2", "T3", "T4", "T5", "T6", "T7", "CN"]).rename(columns={"NN5_UK_1996_97": "NN5 (Anh, 1996–1997)", "external_RU_2015": "Nga (2015)"}).plot(kind="bar", ax=ax[0], rot=0, color=["#4C72B0", "#DD8452"])
ax[0].axhline(1, color="grey", lw=0.8, ls=":"); ax[0].set_title("Nhu cầu chuẩn hóa theo thứ (train + validation)")
ax[0].set_ylabel("so với trung bình của ATM")
lab = {"seasonal_naive": "Seasonal Naive", "dow_mean_8w": "TB 8 tuần cùng thứ", "ridge_retrained": "Ridge (huấn luyện lại)",
       "xgb_zero_shot": "XGBoost NN5 (zero-shot)", "xgb_retrained": "XGBoost (huấn luyện lại)",
       "xgb_retuned": "XGBoost (tinh chỉnh lại)"}
w = fcw.groupby("model").apply(lambda g: (g.loc[g.y_obs, "mean"] - g.loc[g.y_obs, "y_target"]).abs().sum()
                               / g.loc[g.y_obs, "y_target"].sum() * 100).reindex(list(lab))
ax[1].barh([lab[k] for k in w.index], w.values, color=["#999999", "#999999", "#8172B3", "#DD8452", "#55A868", "#2E7D32"])
for y_, v in enumerate(w.values):
    ax[1].text(v + 0.3, y_, f"{v:.2f}", va="center")
ax[1].set_xlim(0, w.max() * 1.13); ax[1].invert_yaxis(); ax[1].set_xlabel("WAPE (%)"); ax[1].set_title("Dữ liệu Nga 2015: WAPE trên 84 ngày kiểm tra")
plt.tight_layout(); plt.savefig(P.figures / "m5_generalization.png", dpi=150); plt.show()
'''

SAVE = r'''
T = P.tables
for name, tab in {"m5_unseen_overall": un_overall, "m5_unseen_by_fold": un_fold, "m5_external_facts": facts,
                  "m5_external_overall": ext_overall, "m5_external_quantile": ext_q,
                  "m5_generalization_tests": tests, "m5_external_xgb_tuning": ext_tune}.items():
    tab.to_csv(T / f"{name}.csv", index=False)
dow.to_csv(T / "m5_external_dow_profile.csv")
ecov.to_csv(T / "m5_external_coverage.csv", index=False)
'''


def make_nb05(setup: str, load: str, summary: str):
    return [
        ("md", INTRO), ("code", setup), ("code", load), ("code", TESTS),
        ("md", "## 1. Mô hình cuối của notebook 03 (tham chiếu)"), ("code", SETUP_MODELS), ("code", NN5_SEEN),
        ("md", "## 2. ATM chưa thấy trong NN5 (leave-ATM-out, 5 nhóm)"), ("code", NN5_UNSEEN),
        ("md", "## 3. Bộ dữ liệu độc lập (Nga, 2015)"), ("code", EXT_LOAD), ("code", EXT_MODELS), ("code", EXT_RETUNE),
        ("md", "## 4. Dải dự báo conformal khi chuyển sang dữ liệu mới"), ("code", EXT_QUANTILE),
        ("md", "## 5. Kiểm định"), ("code", TESTS_STAT),
        ("md", "## 6. Hình và lưu bảng"), ("code", FIGS), ("code", SAVE), ("code", summary),
    ]
