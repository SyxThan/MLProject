"""Generate Kaggle notebooks from cell sources (keeps notebooks thin and diff-able).
Usage: python scripts/build_notebooks.py
"""
from pathlib import Path

import sys

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks" / "kaggle"

SETUP = r'''
# --- Setup: locate project code (Kaggle: attached code dataset; local: repo root) ---
import sys, os, time, platform
from pathlib import Path
T0 = time.time()
if Path("/kaggle/input").exists():
    hits = [p.parents[2] for p in Path("/kaggle/input").rglob("src/data/nn5_loader.py")]
    if not hits:   # code dataset mounted as a zip archive -> extract to /tmp
        import zipfile
        for z in Path("/kaggle/input").rglob("*.zip"):
            with zipfile.ZipFile(z) as zf:
                if "src/data/nn5_loader.py" in zf.namelist():
                    zf.extractall("/tmp/atm_code"); hits = [Path("/tmp/atm_code")]; break
    assert hits, "Attach the dataset containing src/ and config/ (see README)"
    CODE_ROOT = hits[0]
else:
    CODE_ROOT = Path.cwd().resolve().parents[1] if Path.cwd().name == "kaggle" else Path.cwd()
sys.path.insert(0, str(CODE_ROOT))

import importlib, subprocess   # packages that may be missing from the Kaggle image
for _mod, _spec in [("holidays", "holidays"), ("yaml", "pyyaml")]:
    try:
        importlib.import_module(_mod)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", _spec], check=False)

import numpy as np, pandas as pd, matplotlib, statsmodels, holidays, sklearn
print("python", platform.python_version(), "| numpy", np.__version__, "| pandas", pd.__version__,
      "| statsmodels", statsmodels.__version__, "| holidays", holidays.__version__,
      "| sklearn", sklearn.__version__)

from src.utils.config import load_config, get_paths, set_seed, ON_KAGGLE
CFG = load_config(CODE_ROOT / "config" / "simulation.yaml")
SEED = CFG["seed"]; set_seed(SEED)
P = get_paths(CFG)
print("on_kaggle:", ON_KAGGLE, "| raw:", P.raw_file, "| out:", P.out)
'''

NB01 = [
    ("md", "# 01 — Data & EDA (NN5 daily ATM withdrawals)\n"
           "Đọc bản **có missing**, điền khuyết chỉ bằng quá khứ, gán split, chọn mạng lưới 20 ATM, "
           "vẽ 6 biểu đồ EDA + 1 biểu đồ phụ lục. Thống kê mô tả dùng **cửa sổ phân tích = train + validation**, "
           "không nhìn vào backtest/simulation."),
    ("code", SETUP),
    ("md", "## 1. Load + past-only imputation"),
    ("code", r'''
from src.data.nn5_loader import read_tsf, impute_past_only, summarise
raw = read_tsf(P.raw_file, CFG["data"].get("date_offset_days", 0))
imp_cfg = CFG["data"]["imputation"]
df = impute_past_only(raw, zeros_as_missing=CFG["data"]["zeros_as_missing"],
                      max_lookback_weeks=imp_cfg["max_lookback_weeks"])
facts = summarise(df)
assert facts["n_series"] == CFG["data"]["n_series"] and facts["start"] == CFG["data"]["start_date"] \
       and facts["end"] == CFG["data"]["end_date"]
assert df["y"].notna().all()
facts["n_imputed"] = int(df["is_imputed"].sum())
pd.Series(facts)
'''),
    ("md", "## 2. Splits + calendar (GB holidays)"),
    ("code", r'''
from src.data.prepare import assign_split, calendar_frame, select_network
df["split"] = assign_split(df["date"], CFG["splits"])
cal = calendar_frame(CFG["data"]["start_date"], CFG["data"]["end_date"])
split_tab = (df.groupby("split", sort=False)
               .agg(start=("date", "min"), end=("date", "max"), n_days=("date", "nunique"),
                    imputed_rate=("is_imputed", "mean")))
split_tab
'''),
    ("code", r'''
ana_end = pd.Timestamp(CFG["splits"]["validation"]["end"])
ana = df[df["date"] <= ana_end].copy()
from src.data.eda import add_normalised
ana = add_normalised(ana)
print("analysis window:", ana["date"].min().date(), "->", ana["date"].max().date(), len(ana), "rows")
'''),
    ("md", "## 3. Network selection (20 ATM, stratified by CV on train)"),
    ("code", r'''
net = select_network(df, CFG["network"]["n_atm"], CFG["splits"]["train"]["end"], SEED)
NET_IDS = net["atm_id"].tolist()
sf = CFG["units"]["scale_factor"]
net["mean_mvnd_simulated"] = (net["mean"] * sf).round(1)
print(net.groupby("cv_quartile").size().to_dict())
net
'''),
    ("md", "## 4. Figures"),
    ("code", r'''
from src.data import eda
tr_stats = (df[df["split"] == "train"].groupby("atm_id")["y"].agg(["mean", "std"])
              .assign(cv=lambda s: s["std"] / s["mean"]).reset_index())
F = P.figures
figs = [eda.fig_network_total(df, CFG["splits"], F / "01_network_total.png")]
p, dow_tab = eda.fig_day_of_week(ana, F / "02_day_of_week.png"); figs.append(p)
p, dom_tab = eda.fig_day_of_month(ana, F / "03_day_of_month.png"); figs.append(p)
figs.append(eda.fig_atm_variability(tr_stats, NET_IDS, F / "04_atm_variability.png"))
p, corr_tab = eda.fig_correlation(ana, NET_IDS, F / "05_correlation_heatmap.png"); figs.append(p)
p, stl_tab = eda.fig_decomposition(ana, F / "06_stl_decomposition.png"); figs.append(p)
figs.append(eda.fig_missing_pattern(df, F / "A1_missing_zero_pattern.png"))
hol_tab = eda.holiday_effect(ana, cal)
from IPython.display import Image, display
for f in figs: display(Image(filename=str(f)))
'''),
    ("md", "## 5. Tables"),
    ("code", r'''
display(dow_tab, stl_tab, corr_tab, hol_tab)
dom_tab.sort_values("mean", ascending=False).head(6)
'''),
    ("code", r'''
# shared missing days vs GB holidays (are gaps aligned with bank-holiday weekends?)
hol = set(cal.loc[cal["is_holiday_gb"] == 1, "date"])
miss_day = df.groupby("date")["y_raw"].apply(lambda s: s.isna().sum())
shared = miss_day[miss_day > 20].rename("n_series_missing").to_frame()
shared["weekday"] = shared.index.day_name()
shared["nearest_holiday_days"] = [min(abs((d - h).days) for h in hol) for d in shared.index]
shared
'''),
    ("md", "## 6. Save artifacts"),
    ("code", r'''
T = P.tables
df.to_parquet(P.out / "nn5_clean.parquet", index=False)
cal.to_parquet(P.out / "calendar_gb.parquet", index=False)
net.to_csv(P.out / "network_atms.csv", index=False)
pd.Series(facts).to_csv(T / "m1_dataset_facts.csv", header=["value"])
split_tab.to_csv(T / "m1_splits.csv")
dow_tab.to_csv(T / "m1_day_of_week_profile.csv")
dom_tab.to_csv(T / "m1_day_of_month_profile.csv")
corr_tab.to_csv(T / "m1_network_correlation_summary.csv")
stl_tab.to_csv(T / "m1_stl_strength.csv", index=False)
hol_tab.to_csv(T / "m1_holiday_effect.csv")
shared.to_csv(T / "m1_shared_missing_days.csv")
net.to_csv(T / "m1_network_atms.csv", index=False)
'''),
    ("code", r'''
# --- Summary of saved artifacts ---
rows = [(str(f.relative_to(base)), round(f.stat().st_size / 1024, 1))
        for base in {P.out, P.figures.parent, P.tables.parent}
        for f in sorted(base.rglob("*")) if f.is_file() and f.suffix in {".parquet", ".csv", ".png"}
        and f.stat().st_mtime >= T0]
print(pd.DataFrame(rows, columns=["artifact", "KB"]).drop_duplicates().to_string(index=False))
print(f"elapsed {time.time() - T0:.1f}s")
'''),
]


def build(name: str, cells) -> Path:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.cells = [nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src.strip())
                for kind, src in cells]
    path = NB_DIR / name
    nbf.write(nb, path)
    return path


LOAD = r'''
# --- Rebuild clean panel from raw (cheap, keeps each notebook self-contained) ---
from src.data.nn5_loader import read_tsf, impute_past_only
from src.data.prepare import assign_split, calendar_frame
df = impute_past_only(read_tsf(P.raw_file, CFG["data"].get("date_offset_days", 0)), zeros_as_missing=CFG["data"]["zeros_as_missing"],
                      max_lookback_weeks=CFG["data"]["imputation"]["max_lookback_weeks"])
df["split"] = assign_split(df["date"], CFG["splits"])
import pandas as pd
# calendar is known in advance -> extend 14 days past the data so forecasts made near the end have features
cal = calendar_frame(CFG["data"]["start_date"], str((pd.Timestamp(CFG["data"]["end_date"]) + pd.Timedelta(days=14)).date()))
net_path = P.out / "network_atms.csv"
if net_path.exists():
    NET_IDS = pd.read_csv(net_path)["atm_id"].tolist()
else:
    from src.data.prepare import select_network
    NET_IDS = select_network(df, CFG["network"]["n_atm"], CFG["splits"]["train"]["end"], SEED)["atm_id"].tolist()
print(df.shape, "| network:", len(NET_IDS))
'''

SUMMARY = r'''
# --- Summary of artifacts saved by this notebook ---
rows = []
for base in {P.out, P.figures, P.tables}:
    for f in sorted(base.glob("*")):
        if f.is_file() and f.stat().st_mtime >= T0:
            rows.append((str(f), round(f.stat().st_size / 1024, 1)))
print(pd.DataFrame(rows, columns=["artifact", "KB"]).to_string(index=False))
print(f"elapsed {time.time() - T0:.1f}s")
'''

NB02 = [
    ("md", "# 02 — Features, baselines & rolling-origin backtest\n"
           "Chiến lược **Direct multi-horizon** (h = 1..7, 1 model global có feature `horizon`): "
           "mọi feature lấy từ dữ liệu ≤ ngày gốc `t0`. Lag cùng thứ `y[target−7k]` hợp lệ vì h ≤ 7. "
           "Target chuẩn hóa theo mean 28 ngày quá khứ của từng ATM.\n\n"
           "Mô hình ở notebook này: **Seasonal Naive**, **Historical mean cùng thứ (8 tuần)**, **Ridge**. "
           "Chỉ chấm điểm trên ngày có quan sát thật (không chấm trên giá trị đã điền)."),
    ("code", SETUP),
    ("code", LOAD),
    ("md", "## 1. Leakage tests (chạy ngay trong notebook)"),
    ("code", r'''
import subprocess
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                    *[str(CODE_ROOT / "tests" / f) for f in ("test_imputation.py", "test_prepare.py", "test_leakage.py")]],
                   capture_output=True, text=True, cwd=str(CODE_ROOT))
print(r.stdout[-1500:]); assert r.returncode == 0, r.stderr[-2000:]
'''),
    ("md", "## 2. Feature frames"),
    ("code", r'''
from src.forecasting.backtest import Panel, stage_frames, fit_rows, christmas_mask
from src.forecasting.features import feature_columns
panel = Panel.from_long(df, cal)
F = stage_frames(panel, CFG)
pd.DataFrame({k: {"rows": len(v), "first_origin": v["origin_date"].min().date(),
                  "last_origin": v["origin_date"].max().date(),
                  "last_target": v["target_date"].max().date(),
                  "observed_targets": int(v["y_obs"].sum())} for k, v in F.items()}).T
'''),
    ("code", r'''
FEATS = feature_columns(F["train"])
print(len(FEATS), "features:", FEATS)
'''),
    ("md", "## 3. Tune Ridge alpha on validation (fit on train only)"),
    ("code", r'''
from src.forecasting.models import seasonal_naive, dow_mean, RidgeDirect, to_long
from src.forecasting.metrics import metric_table
tr = fit_rows(F["train"]); va = F["val"]
tune = []
for a in CFG["forecasting"]["ridge_alphas"]:
    m = RidgeDirect(a).fit(tr)
    tune.append({"alpha": a, **metric_table(to_long(va, "ridge", m.predict(va))).iloc[0][["WAPE", "sMAPE", "RMSE"]].to_dict()})
tune = pd.DataFrame(tune); BEST_ALPHA = tune.loc[tune["WAPE"].idxmin(), "alpha"]
val_base = metric_table(pd.concat([to_long(va, "seasonal_naive", seasonal_naive(va)),
                                   to_long(va, "dow_mean_8w", dow_mean(va, CFG["forecasting"]["dow_mean_weeks"]))]))
display(tune.round(3), val_base.round(3)); print("best alpha:", BEST_ALPHA)
'''),
    ("md", "## 4. Final fit on train+validation → backtest (12 origins, step 7)"),
    ("code", r'''
ridge = RidgeDirect(BEST_ALPHA).fit(fit_rows(F["trainval"]))
bt = F["backtest"]
fc = pd.concat([
    to_long(bt, "seasonal_naive", seasonal_naive(bt)),
    to_long(bt, "dow_mean_8w", dow_mean(bt, CFG["forecasting"]["dow_mean_weeks"])),
    to_long(bt, "ridge", ridge.predict(bt)),
], ignore_index=True)
fc["is_network"] = fc["atm_id"].isin(NET_IDS)
fc["is_christmas"] = christmas_mask(fc, CFG)
assert (fc["target_date"] > fc["origin_date"]).all()
fc.groupby("model").size()
'''),
    ("code", r'''
views = {"all_111": fc, "all_111_ex_xmas": fc[~fc["is_christmas"]],
         "network_20": fc[fc["is_network"]], "network_20_ex_xmas": fc[fc["is_network"] & ~fc["is_christmas"]]}
overall = pd.concat([metric_table(v).assign(view=k) for k, v in views.items()])
overall = overall[["view", "model", "MAE", "RMSE", "WAPE", "sMAPE", "Bias%", "n"]]
overall.round(2)
'''),
    ("code", r'''
by_origin = metric_table(fc, ["origin_date"])
by_atm = metric_table(fc[fc["is_network"]], ["atm_id"])
by_atm.pivot(index="atm_id", columns="model", values="WAPE").round(2).sort_values("ridge")
'''),
    ("md", "### Supplementary: daily origins (78 origins)\n"
           "Origin tuần đều là Chủ nhật ⇒ horizon h luôn trùng một thứ cố định (h=4 luôn là thứ Năm). "
           "Để đọc **sai số theo horizon** cho đúng, chạy thêm backtest với origin mỗi ngày (cùng model đã fit)."),
    ("code", r'''
btd = F["backtest_daily"]
fcd = pd.concat([
    to_long(btd, "seasonal_naive", seasonal_naive(btd)),
    to_long(btd, "dow_mean_8w", dow_mean(btd, CFG["forecasting"]["dow_mean_weeks"])),
    to_long(btd, "ridge", ridge.predict(btd)),
], ignore_index=True)
fcd["is_network"] = fcd["atm_id"].isin(NET_IDS); fcd["is_christmas"] = christmas_mask(fcd, CFG)
by_h = metric_table(fcd, ["horizon"])
overall_daily = metric_table(fcd).assign(view="all_111_daily_origins")
display(overall_daily.round(2))
by_h.pivot(index="horizon", columns="model", values="WAPE").round(2)
'''),
    ("md", "## 5. Significance: Ridge vs baselines\n"
           "* **Paired bootstrap** trên WAPE theo origin tuần (12 origin, CI 95%).\n"
           "* **Diebold–Mariano** (loss = |e|, trung bình theo ATM cho mỗi ngày mục tiêu, Newey–West lag 6): "
           "(a) gộp mọi horizon trên backtest tuần (84 ngày liên tiếp), (b) từng horizon trên backtest origin hằng ngày."),
    ("code", r'''
from src.forecasting.metrics import bootstrap_wape_diff, diebold_mariano
R = CFG["backtest"]["bootstrap_reps"]
pairs = [("ridge", "seasonal_naive"), ("ridge", "dow_mean_8w"), ("dow_mean_8w", "seasonal_naive")]
boot = pd.DataFrame([bootstrap_wape_diff(fc, a, b, R, SEED) for a, b in pairs])
dm = pd.DataFrame([diebold_mariano(fc, a, b).__or__({"backtest": "weekly"}) for a, b in pairs]
                  + [diebold_mariano(fcd, a, b, h).__or__({"backtest": "daily"})
                     for a, b in pairs[:2] for h in range(1, 8)])
display(boot.round(4)); dm.round(4)
'''),
    ("md", "## 6. Figures"),
    ("code", r'''
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
by_h.pivot(index="horizon", columns="model", values="WAPE").plot(marker="o", ax=axes[0])
axes[0].set(title="WAPE by horizon (daily origins, 111 ATM)", ylabel="WAPE %")
bo = by_origin.pivot(index="origin_date", columns="model", values="WAPE")
bo.index = pd.to_datetime(bo.index).date
bo.plot(marker="o", ax=axes[1]); axes[1].set(title="WAPE by forecast origin (week)", ylabel="WAPE %")
axes[1].tick_params(axis="x", rotation=45)
fig.tight_layout(); fig.savefig(P.figures / "m2_wape_horizon_origin.png", dpi=130); plt.show()
'''),
    ("code", r'''
show = [NET_IDS[0], NET_IDS[-1]]
fig, axes = plt.subplots(len(show), 1, figsize=(14, 3.6 * len(show)))
for ax, atm in zip(axes, show):
    d = fc[(fc["atm_id"] == atm) & (fc["horizon"] == 1)]
    act = d.drop_duplicates("target_date").set_index("target_date")["y_target"]
    ax.plot(act.index, act, "k.-", lw=1, label="actual")
    for m in ["seasonal_naive", "ridge"]:
        s = d[d["model"] == m].set_index("target_date")["mean"]
        ax.plot(s.index, s, lw=1.2, label=f"{m} (h=1)")
    ax.set(title=f"{atm}: actual vs 1-step forecasts in backtest", ylabel="NN5 units"); ax.legend()
fig.tight_layout(); fig.savefig(P.figures / "m2_actual_vs_forecast.png", dpi=130); plt.show()
'''),
    ("md", "## 7. Save artifacts"),
    ("code", r'''
import joblib
cols = ["atm_id", "origin_date", "target_date", "horizon", "model", "p50", "p80", "p90", "mean",
        "y_target", "y_obs", "is_network", "is_christmas"]
fc[cols].to_parquet(P.out / "forecasts_m2_baselines.parquet", index=False)
joblib.dump(ridge, P.out / "model_ridge.pkl")
T = P.tables
tune.to_csv(T / "m2_ridge_alpha_tuning.csv", index=False)
val_base.to_csv(T / "m2_validation_baselines.csv", index=False)
pd.concat([overall, overall_daily]).to_csv(T / "m2_backtest_overall.csv", index=False)
fcd[cols].to_parquet(P.out / "forecasts_m2_baselines_daily_origins.parquet", index=False)
by_h.to_csv(T / "m2_backtest_by_horizon.csv", index=False)
by_origin.to_csv(T / "m2_backtest_by_origin.csv", index=False)
by_atm.to_csv(T / "m2_backtest_by_atm_network.csv", index=False)
boot.to_csv(T / "m2_bootstrap_wape.csv", index=False)
dm.to_csv(T / "m2_diebold_mariano.csv", index=False)
'''),
    ("code", SUMMARY),
]

NB03 = [
    ("md", "# 03 — RF / XGBoost / SARIMA-ETS, quantile forecasts, SHAP\n"
           "Cùng khung Direct multi-horizon và cùng backtest 12 origin như notebook 02. Tune trên validation "
           "(fit trên train), fit lại trên train+validation để backtest. Cuối notebook: fit lại trên toàn bộ dữ liệu "
           "đến hết backtest và **sinh dự báo hằng ngày cho simulation_holdout** (input của M4)."),
    ("code", SETUP),
    ("code", LOAD),
    ("code", r'''
import subprocess
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                    *[str(CODE_ROOT / "tests" / f) for f in ("test_imputation.py", "test_prepare.py", "test_leakage.py")]],
                   capture_output=True, text=True, cwd=str(CODE_ROOT))
print(r.stdout[-300:]); assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
import xgboost, joblib
print("xgboost", xgboost.__version__)
'''),
    ("md", "## 1. Frames + demand-profile clusters"),
    ("code", r'''
from src.forecasting.backtest import Panel, stage_frames, holdout_frames, fit_rows, christmas_mask
from src.forecasting.clusters import profile_clusters
from src.forecasting.models import (seasonal_naive, dow_mean, RidgeDirect, RFDirect, XGBDirect,
                                    ConformalResiduals, add_static, to_long, to_long_q)
from src.forecasting.metrics import metric_table, quantile_table, bootstrap_wape_diff, diebold_mariano
FC = CFG["forecasting"]; QS = FC["quantiles"]
panel = Panel.from_long(df, cal)
clusters = profile_clusters(df, CFG["splits"]["train"]["end"], FC["n_demand_clusters"], SEED)
F = {k: add_static(v, clusters, panel.atm_ids) for k, v in stage_frames(panel, CFG).items()}
print({k: len(v) for k, v in F.items()})
display(clusters.groupby("cluster").agg(n=("atm_id", "size"), cv=("cv", "mean"),
        thu=("dow_3", "mean"), sat=("dow_5", "mean"), month_end=("dom_b4", "mean")).round(3))
print("network ATMs per cluster:", clusters[clusters["atm_id"].isin(NET_IDS)]["cluster"].value_counts().sort_index().to_dict())
'''),
    ("md", '## 2. Model selection by time-series cross-validation (train + validation only)\n4 fold expanding-window, mỗi fold 56 ngày; fold 1 chứa Giáng sinh 1996, fold 4 trùng tập validation. Mỗi fold: fit trên các dòng có **ngày mục tiêu trước** đầu fold, đánh giá trên mọi origin hằng ngày trong fold. Tập backtest (test) và holdout **không** được dùng ở bước này. Với mỗi cấu hình ta ghi cả WAPE trên tập huấn luyện (in-sample) và WAPE cross-validation → chẩn đoán **quá khớp / thiếu khớp** (bias–variance).'),
    ("code", r'''
from src.forecasting.tuning import grid_search, random_grid
from src.forecasting.models import make_course_model, GaussianResiduals
FOLDS = FC["cv_folds"]; TVF = F["trainval"]
SPACE = FC["xgb_search"]["space"]; N_TRIALS = FC["xgb_search"]["n_trials"]
CG = FC["course_grids"]; RF_GRID = FC["rf_cv_grid"]
if os.environ.get("ATM_SMOKE"):          # quick end-to-end check only
    FOLDS = FOLDS[-1:]; N_TRIALS = 2; RF_GRID = RF_GRID[:1]
    CG = {k: {p: v[:2] for p, v in g.items()} for k, g in CG.items()}
    print("SMOKE MODE")
pd.DataFrame(FOLDS)
'''),
    ("code", r'''
# XGBoost: random search (L1 objective = consistent with WAPE)
t = time.time()
def mk_xgb(use_atm, **p):
    return XGBDirect(SEED, use_atm=use_atm, **p)
xgb_tune = grid_search(mk_xgb, random_grid(SPACE, N_TRIALS, SEED), TVF, FOLDS, "xgboost")
b = xgb_tune.iloc[0]
XGB_USE_ATM = bool(b["use_atm"])
XGB_P = {k: (int(b[k]) if k in ("max_depth", "min_child_weight", "n_estimators") else float(b[k]))
         for k in SPACE if k != "use_atm"}
XGB_NTREE = XGB_P.pop("n_estimators"); XQ_NTREE = XGB_NTREE
print(f"best XGB {XGB_P} trees={XGB_NTREE} use_atm={XGB_USE_ATM} ({time.time() - t:.0f}s)")
xgb_tune.round(3).head(8)
'''),
    ("code", r'''
# Random forest: small grid (100 trees, 20% bootstrap samples during CV for speed)
rf_tune = grid_search(lambda **g: RFDirect(SEED, n_estimators=100, max_samples=0.2, **g), RF_GRID, TVF, FOLDS,
                      "random_forest")
best_rf = {k: rf_tune.iloc[0][k] for k in RF_GRID[0]}
best_rf["min_samples_leaf"] = int(best_rf["min_samples_leaf"])
print("best RF", best_rf)
rf_tune.round(3)
'''),
    ("code", r'''
# Syllabus models: Ridge (Slide2), KNN (Slide4), decision tree (Slide6), SVR (Slide7).
# Validation curves = train vs CV error across the complexity parameter (bias-variance).
course_tune, BEST_COURSE = {}, {}
makers = {"ridge": lambda alpha: RidgeDirect(alpha),
          "knn": lambda k: make_course_model("knn", SEED, k=k),
          "decision_tree": lambda max_depth: make_course_model("decision_tree", SEED, max_depth=max_depth),
          "svr": lambda C: make_course_model("svr", SEED, C=C)}
for name, grid in CG.items():
    (param, values), = grid.items()
    course_tune[name] = grid_search(lambda **p: makers[name](**p), [{param: v} for v in values], TVF, FOLDS, name)
    BEST_COURSE[name] = {param: course_tune[name].iloc[0][param]}
print(BEST_COURSE)
'''),
    ("code", r'''
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 4, figsize=(20, 3.8))
for ax, (name, tab) in zip(axes, course_tune.items()):
    param = [c for c in tab.columns if c not in ("cv_wape", "cv_sd", "train_wape", "sec") and not c.startswith("fold_")][0]
    t_ = tab.sort_values(param)
    ax.plot(t_[param], t_["train_wape"], "o-", label="train (in-sample)")
    ax.errorbar(t_[param], t_["cv_wape"], yerr=t_["cv_sd"], fmt="o-", capsize=3, label="time-series CV")
    if name in ("ridge", "svr", "knn"):
        ax.set_xscale("log")
    ax.set(title=f"{name}: validation curve", xlabel=param, ylabel="WAPE %"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(P.figures / "m3_validation_curves.png", dpi=130); plt.show()
'''),
    ("code", r'''
# Uncertainty models calibrated OUT-OF-SAMPLE on the validation split (daily origins):
#  * quantile XGB (pinball loss)   * conformal residual quantiles   * Gaussian MLE residuals (Slide5)
t = time.time()
tr, va, vad = fit_rows(F["train"]), F["val"], F["val_daily"]
xq_tr = XGBDirect(SEED, quantiles=QS, use_atm=XGB_USE_ATM, **{**XGB_P, "n_estimators": XQ_NTREE}).fit(tr)
qv = xq_tr.predict(va)
val_q = quantile_table(to_long_q(va, "xgb_quantile", qv[:, 0], qv))
xp_tr = XGBDirect(SEED, use_atm=XGB_USE_ATM, **{**XGB_P, "n_estimators": XGB_NTREE}).fit(tr)
pv = xp_tr.predict(vad)
conf = ConformalResiduals(QS).fit(vad, pv)
gauss = GaussianResiduals(QS).fit(vad, pv)
print(f"{time.time() - t:.0f}s")
display(val_q.round(3)); display(conf.table.round(3)); pd.DataFrame({"mu_MLE": gauss.mu, "sigma_MLE": gauss.sigma}).round(4)
'''),
    ("md", '## 3. Final fit on train+validation (selected hyper-parameters) → backtest'),
    ("code", r'''
tv = fit_rows(F["trainval"]); fitted = {}; t = time.time()
fitted["linear_ols"] = make_course_model("linear_ols").fit(tv)
fitted["ridge"] = RidgeDirect(**BEST_COURSE["ridge"]).fit(tv)
fitted["knn"] = make_course_model("knn", SEED, k=int(BEST_COURSE["knn"]["k"])).fit(tv)
fitted["decision_tree"] = make_course_model("decision_tree", SEED, max_depth=int(BEST_COURSE["decision_tree"]["max_depth"])).fit(tv)
fitted["svr"] = make_course_model("svr", SEED, C=float(BEST_COURSE["svr"]["C"])).fit(tv)
fitted["random_forest"] = RFDirect(SEED, **best_rf).fit(tv)
fitted["xgboost"] = XGBDirect(SEED, use_atm=XGB_USE_ATM, **{**XGB_P, "n_estimators": XGB_NTREE}).fit(tv)
fitted["xgb_quantile"] = XGBDirect(SEED, quantiles=QS, use_atm=XGB_USE_ATM, **{**XGB_P, "n_estimators": XQ_NTREE}).fit(tv)
print(f"final fits {time.time() - t:.0f}s")
POINT_MODELS = ["linear_ols", "ridge", "knn", "decision_tree", "svr", "random_forest", "xgboost"]

def predict_all(X):
    out = [to_long(X, "seasonal_naive", seasonal_naive(X)),
           to_long(X, "dow_mean_8w", dow_mean(X, FC["dow_mean_weeks"]))]
    pts = {}
    for name in POINT_MODELS:
        pts[name] = fitted[name].predict(X)
        out.append(to_long(X, name, pts[name]))
    q = fitted["xgb_quantile"].predict(X)
    out.append(to_long_q(X, "xgb_quantile", q[:, 0], q))
    xp = pts["xgboost"]
    out.append(to_long_q(X, "xgb_conformal", xp, conf.predict(X, xp)))
    out.append(to_long_q(X, "xgb_gauss_mle", xp, gauss.predict(X, xp)))
    fc = pd.concat(out, ignore_index=True)
    fc["is_network"] = fc["atm_id"].isin(NET_IDS); fc["is_christmas"] = christmas_mask(fc, CFG)
    return fc

fc = predict_all(F["backtest"]); fcd = predict_all(F["backtest_daily"])
'''),
    ("code", r'''
# Over/under-fitting diagnosis: train (in-sample) vs time-series CV vs test (backtest) WAPE
sub = tv.sample(20000, random_state=SEED)
cvres = {"xgboost": xgb_tune.iloc[0], "random_forest": rf_tune.iloc[0],
         **{k: v.iloc[0] for k, v in course_tune.items()}}
diag = []
for name in POINT_MODELS:
    tr_w = metric_table(to_long(sub, name, fitted[name].predict(sub)))["WAPE"].iloc[0]
    te_w = metric_table(fc[fc["model"] == name])["WAPE"].iloc[0]
    cv = cvres.get(name)
    diag.append({"model": name, "train_WAPE": tr_w,
                 "cv_WAPE": None if cv is None else cv["cv_wape"], "cv_sd": None if cv is None else cv["cv_sd"],
                 "test_WAPE": te_w, "gap_test_minus_train": te_w - tr_w})
fit_diag = pd.DataFrame(diag).sort_values("test_WAPE")
fit_diag.round(2)
'''),
    ("md", "## 4. SARIMA / ETS per ATM (network 20, 12 weekly origins, last 52 weeks)"),
    ("code", r'''
from src.forecasting.stats_models import forecast_stats, stats_to_frame
t = time.time()
bt = F["backtest"]; bt_net = bt[bt["atm_id"].isin(NET_IDS)]
origins = np.sort(bt["origin_idx"].unique())
rows = [panel.atm_ids.index(a) for a in NET_IDS]
st = forecast_stats(panel.Y, panel.atm_ids, rows, origins, window=FC["stats_window_days"])
extra = [to_long(bt_net, m, stats_to_frame(st[m], bt_net, NET_IDS, origins)) for m in ("sarima", "ets")]
for e in extra:
    e["is_network"] = True; e["is_christmas"] = christmas_mask(e, CFG)
fc = pd.concat([fc] + extra, ignore_index=True)
print(f"{len(rows) * len(origins)} x 2 fits in {time.time() - t:.0f}s")
'''),
    ("md", "## 5. Point accuracy"),
    ("code", r'''
views = {"all_111": fc[fc["model"].ne("sarima") & fc["model"].ne("ets")],
         "all_111_ex_xmas": fc[~fc["is_christmas"] & fc["model"].ne("sarima") & fc["model"].ne("ets")],
         "network_20": fc[fc["is_network"]], "network_20_ex_xmas": fc[fc["is_network"] & ~fc["is_christmas"]],
         "all_111_daily_origins": fcd}
overall = pd.concat([metric_table(v).assign(view=k) for k, v in views.items()])
overall = overall[["view", "model", "MAE", "RMSE", "WAPE", "sMAPE", "Bias%", "n"]]
overall.pivot(index="model", columns="view", values="WAPE").round(2).sort_values("all_111")
'''),
    ("code", r'''
by_h = metric_table(fcd, ["horizon"]); by_origin = metric_table(fc[fc["is_network"]], ["origin_date"])
by_atm = metric_table(fc[fc["is_network"]], ["atm_id"])
display(by_h.pivot(index="horizon", columns="model", values="WAPE").round(2))
wa = by_atm.pivot(index="atm_id", columns="model", values="WAPE")
print("network ATMs where each model is best:", wa.idxmin(axis=1).value_counts().to_dict())
wa.round(1)
'''),
    ("md", "## 6. Quantile forecasts: coverage & pinball\n"
           "Coverage lý tưởng: P50 ≈ 0.5, P80 ≈ 0.8, P90 ≈ 0.9. sPinball = pinball / mean|y| × 100."),
    ("code", r'''
qviews = {"all_111": fc, "all_111_ex_xmas": fc[~fc["is_christmas"]], "network_20": fc[fc["is_network"]],
          "all_111_daily_origins": fcd}
qtab = pd.concat([quantile_table(v).assign(view=k) for k, v in qviews.items()])
qtab_h = quantile_table(fcd, ["horizon"])
display(qtab.round(3)); qtab_h.round(3)
'''),
    ("md", "## 7. Significance (best point model vs others)"),
    ("code", r'''
pt = overall[(overall["view"] == "all_111") & overall["model"].isin(POINT_MODELS)]
BEST = pt.loc[pt["WAPE"].idxmin(), "model"]; print("best point model:", BEST)
R = CFG["backtest"]["bootstrap_reps"]
others = [m for m in ["seasonal_naive", "dow_mean_8w"] + POINT_MODELS if m != BEST]
boot = pd.DataFrame([bootstrap_wape_diff(fc, BEST, b, R, SEED) for b in others])
# exact sign-flip test over the 12 origins (no i.i.d. resampling assumption) + Holm per family
from src.forecasting.metrics import sign_flip_test, holm
sflip = pd.DataFrame([sign_flip_test(fc, BEST, b) for b in others])
boot["p_holm"] = holm(boot["p_value"]); sflip["p_holm"] = holm(sflip["p_value"])
boot = boot.merge(sflip[["model_b", "origins_a_better", "p_value", "p_holm"]].rename(
    columns={"p_value": "p_signflip", "p_holm": "p_signflip_holm"}), on="model_b")
fnet = fc[fc["is_network"]]
dm = pd.DataFrame([diebold_mariano(fc, BEST, b) | {"view": "all_111"} for b in others]
                  + [diebold_mariano(fnet, BEST, b) | {"view": "network_20"} for b in ["sarima", "ets"]]
                  + [diebold_mariano(fcd, BEST, b) | {"view": "all_111_daily_origins"} for b in others])
dm["p_holm"] = dm.groupby("view")["p_value"].transform(lambda v: holm(v.to_numpy()))
display(boot.round(4)); dm.round(4)
'''),
    ("md", "## 8. Explainability (RQ1): gain importance + SHAP"),
    ("code", r'''
import shap, matplotlib.pyplot as plt
xm = fitted["xgboost"]
gain = pd.Series(xm.model.get_booster().get_score(importance_type="total_gain")).sort_values(ascending=False)
gain = (gain / gain.sum() * 100).rename("gain_%")
Xs = F["backtest"].sample(min(FC["shap_sample"], len(F["backtest"])), random_state=SEED)[xm.cols]
expl = shap.TreeExplainer(xm.model)
sv = expl(Xs)
shap_imp = pd.Series(np.abs(sv.values).mean(0), index=xm.cols).sort_values(ascending=False).rename("mean_|SHAP|")
imp = pd.concat([gain, shap_imp], axis=1).sort_values("mean_|SHAP|", ascending=False)
plt.figure(); shap.plots.bar(sv, max_display=15, show=False)
plt.title("XGBoost mean |SHAP| (normalised target)"); plt.tight_layout()
plt.savefig(P.figures / "m3_shap_bar.png", dpi=130); plt.show()
plt.figure(); shap.plots.beeswarm(sv, max_display=15, show=False); plt.tight_layout()
plt.savefig(P.figures / "m3_shap_beeswarm.png", dpi=130); plt.show()
imp.head(20).round(4)
'''),
    ("code", r'''
# feature-group view of SHAP (answers "which information drives the forecast?")
def group(c):
    if c.startswith("sdw"): return "same-weekday lags"
    if c.startswith("lag_o"): return "recent lags (origin)"
    if c.startswith(("rmean", "rstd", "rmed")): return "rolling stats"
    if c in ("day_of_week", "is_weekend"): return "weekday"
    if "christmas" in c or "holiday" in c: return "holidays / Christmas"
    if c in ("day_of_month", "month"): return "month calendar"
    if c in ("cluster", "atm_cat"): return "ATM identity / cluster"
    return c
shap_group = (shap_imp.groupby(shap_imp.index.map(group)).sum() / shap_imp.sum() * 100).sort_values(ascending=False).rename("share_%")
shap_group.round(1)
'''),
    ("md", "## 9. Figures"),
    ("code", r'''
fig, axes = plt.subplots(1, 3, figsize=(18, 4))
by_h.pivot(index="horizon", columns="model", values="WAPE").plot(marker="o", ax=axes[0])
axes[0].set(title="WAPE by horizon (daily origins, 111 ATM)", ylabel="WAPE %")
bo = by_origin.pivot(index="origin_date", columns="model", values="WAPE"); bo.index = pd.to_datetime(bo.index).date
bo[["seasonal_naive", "ridge", "xgboost", "sarima", "ets"]].plot(marker="o", ax=axes[1])
axes[1].set(title="WAPE by origin (network 20)", ylabel="WAPE %"); axes[1].tick_params(axis="x", rotation=45)
cov = qtab_h[qtab_h["model"] == "xgb_quantile"].set_index("horizon")[["coverage_0.5", "coverage_0.8", "coverage_0.9"]]
cov.plot(marker="o", ax=axes[2]); [axes[2].axhline(v, ls="--", c="grey", lw=0.8) for v in (0.5, 0.8, 0.9)]
axes[2].set(title="xgb_quantile coverage by horizon (daily origins)", ylim=(0.3, 1))
fig.tight_layout(); fig.savefig(P.figures / "m3_accuracy_coverage.png", dpi=130); plt.show()
'''),
    ("code", r'''
atm = NET_IDS[-1]
d = fc[(fc["atm_id"] == atm) & (fc["horizon"] == 1)]
q = d[d["model"] == "xgb_quantile"].set_index("target_date").sort_index()
fig, ax = plt.subplots(figsize=(14, 4))
ax.fill_between(q.index, q["p50"], q["p90"], alpha=0.25, label="P50–P90")
ax.plot(q.index, q["p50"], lw=1.2, label="P50")
ax.plot(q.index, q["p80"], lw=0.8, ls="--", label="P80")
ax.plot(q.index, q["y_target"], "k.", label="actual")
ax.set(title=f"{atm}: quantile forecasts (h=1, weekly origins)", ylabel="NN5 units"); ax.legend()
fig.tight_layout(); fig.savefig(P.figures / "m3_quantile_band.png", dpi=130); plt.show()
'''),
    ("md", "## 10. Refit on data up to backtest end → daily forecasts for simulation_holdout (M4 input)\n"
           "Siêu tham số giữ nguyên từ bước tune. Conformal được hiệu chỉnh lại bằng residual **out-of-sample** "
           "trên backtest (model train+val). Không model nào thấy target trong holdout."),
    ("code", r'''
t = time.time()
H = {k: add_static(v, clusters, panel.atm_ids) for k, v in holdout_frames(panel, CFG).items()}
ff = fit_rows(H["fullfit"])
conf_bt = ConformalResiduals(QS).fit(F["backtest_daily"], fitted["xgboost"].predict(F["backtest_daily"]))
fitted_bt = dict(fitted)   # keep backtest models for saving
fitted = {"linear_ols": make_course_model("linear_ols").fit(ff),
          "ridge": RidgeDirect(**BEST_COURSE["ridge"]).fit(ff),
          "knn": make_course_model("knn", SEED, k=int(BEST_COURSE["knn"]["k"])).fit(ff),
          "decision_tree": make_course_model("decision_tree", SEED, max_depth=int(BEST_COURSE["decision_tree"]["max_depth"])).fit(ff),
          "svr": make_course_model("svr", SEED, C=float(BEST_COURSE["svr"]["C"])).fit(ff),
          "random_forest": RFDirect(SEED, **best_rf).fit(ff),
          "xgboost": XGBDirect(SEED, use_atm=XGB_USE_ATM, **{**XGB_P, "n_estimators": XGB_NTREE}).fit(ff),
          "xgb_quantile": XGBDirect(SEED, quantiles=QS, use_atm=XGB_USE_ATM, **{**XGB_P, "n_estimators": XQ_NTREE}).fit(ff)}
gauss = GaussianResiduals(QS).fit(F["backtest_daily"], fitted_bt["xgboost"].predict(F["backtest_daily"]))
conf = conf_bt
fh = predict_all(H["holdout"])
assert fh["origin_date"].min() >= pd.Timestamp(CFG["splits"]["test_backtest"]["end"])
assert H["fullfit"]["target_date"].max() <= pd.Timestamp(CFG["splits"]["test_backtest"]["end"])
print(f"holdout forecasts: {fh['origin_date'].nunique()} origins, {len(fh)} rows ({time.time() - t:.0f}s)")
display(conf_bt.table.round(3))
metric_table(fh[fh["is_network"]]).round(2)
'''),
    ("md", "## 11. Save artifacts"),
    ("code", r'''
cols = ["atm_id", "origin_date", "target_date", "horizon", "model", "p50", "p80", "p90", "mean",
        "y_target", "y_obs", "is_network", "is_christmas"]
fc[cols].to_parquet(P.out / "forecasts.parquet", index=False)                 # backtest, weekly origins
fcd[cols].to_parquet(P.out / "forecasts_backtest_daily.parquet", index=False)
fh[cols].to_parquet(P.out / "forecasts_holdout.parquet", index=False)         # M4 input
clusters.to_csv(P.out / "demand_clusters.csv", index=False)
# Random forests are large (hundreds of MB) and cheap to refit -> not pickled
slim = lambda d: {k: v for k, v in d.items() if k != "random_forest"}
joblib.dump({"backtest_models": slim(fitted_bt), "holdout_models": slim(fitted), "conformal_holdout": conf_bt,
             "xgb_params": XGB_P, "xgb_use_atm": XGB_USE_ATM, "xgb_trees": XGB_NTREE,
             "xq_trees": XQ_NTREE, "rf_params": best_rf}, P.out / "models_m3.pkl")
T = P.tables
for name, tab in {"m3_xgb_tuning": xgb_tune, "m3_rf_tuning": rf_tune, "m3_val_quantile": val_q,
                  "m3_backtest_overall": overall, "m3_backtest_by_horizon": by_h,
                  "m3_backtest_by_origin_network": by_origin, "m3_backtest_by_atm_network": by_atm,
                  "m3_quantile_overall": qtab, "m3_quantile_by_horizon": qtab_h,
                  "m3_bootstrap_wape": boot, "m3_diebold_mariano": dm, "m3_clusters": clusters,
                  "m3_fit_diagnosis": fit_diag,
                  **{f"m3_validation_curve_{k}": v for k, v in course_tune.items()}}.items():
    tab.to_csv(T / f"{name}.csv", index=False)
imp.to_csv(T / "m3_feature_importance.csv"); shap_group.to_csv(T / "m3_shap_by_group.csv")
'''),
    ("code", SUMMARY),
]

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nb04_cells import make_nb04a, make_nb04b  # noqa: E402
from nb03b_cells import make_nb03b  # noqa: E402
from nb03c_cells import make_nb03c  # noqa: E402
from nb03d_cells import make_nb03d  # noqa: E402
from nb05_cells import make_nb05  # noqa: E402
from nb06_cells import make_nb06  # noqa: E402
from nb04_cells import CELL_DEPS, CELL_INPUTS, CELL_Q_CHECK  # noqa: E402

NB03B = make_nb03b(SETUP, LOAD, SUMMARY)
NB03C = make_nb03c(SETUP, LOAD, SUMMARY)
NB03D = make_nb03d(SETUP, LOAD, SUMMARY)
NB04A = make_nb04a(SETUP, LOAD, SUMMARY)
NB04B = make_nb04b(SETUP, LOAD, SUMMARY)
NB05 = make_nb05(SETUP, LOAD, SUMMARY)
NB06 = make_nb06(SETUP, LOAD, SUMMARY, CELL_DEPS, CELL_INPUTS, CELL_Q_CHECK)

NOTEBOOKS = {"01": ("01_data_eda.ipynb", NB01), "02": ("02_features_backtest.ipynb", NB02),
             "03": ("03_models_tuning_quantile.ipynb", NB03),
             "03b": ("03b_deep_learning.ipynb", NB03B),
             "03c": ("03c_model_assessment.ipynb", NB03C),
             "03d": ("03d_spike_classification.ipynb", NB03D),
             "04a": ("04a_allocation_main_experiment.ipynb", NB04A),
             "04b": ("04b_sensitivity_tradeoff_rq3.ipynb", NB04B),
             "05": ("05_generalization.ipynb", NB05),
             "06": ("06_review_checks.ipynb", NB06)}

if __name__ == "__main__":
    import sys
    keys = sys.argv[1:] or list(NOTEBOOKS)   # e.g. `python scripts/build_notebooks.py 03`
    for k in keys:
        print(build(*NOTEBOOKS[k]))
