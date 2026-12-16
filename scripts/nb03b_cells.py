"""Cells of notebook 03b (deep learning: LSTM + TCN). Imported by build_notebooks.py."""

TORCH_FIRST = r"""
# Import torch before pandas: on Windows, loading pandas/pyarrow first breaks torch's DLLs.
import torch
print("torch", torch.__version__, "| cuda:", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
"""

CELL_TESTS = r"""
import subprocess
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *[str(CODE_ROOT / "tests" / f) for f in ("test_imputation.py", "test_prepare.py", "test_leakage.py", "test_deep.py")]],
                   capture_output=True, text=True, cwd=str(CODE_ROOT))
print(r.stdout[-400:]); assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]
"""

CELL_FRAMES = r"""
from src.forecasting.backtest import Panel, stage_frames, holdout_frames, christmas_mask
from src.forecasting.deep import windows_for_frame, predictions_to_frame, DeepEnsemble
from src.forecasting.models import to_long
from src.forecasting.metrics import metric_table, bootstrap_wape_diff, diebold_mariano
DL = dict(CFG["forecasting"]["deep"])
if os.environ.get("ATM_SMOKE"):                     # quick end-to-end check only
    DL.update(epochs_max=3, patience=2, n_seeds=1)
    print("SMOKE MODE")
torch.manual_seed(SEED)
panel = Panel.from_long(df, cal)
F = stage_frames(panel, CFG)
HF = holdout_frames(panel, CFG)
W = {k: windows_for_frame(panel, v) for k, v in {**F, **HF}.items()}
pd.DataFrame({k: {"windows": len(w), "observed_targets": int(w.mask.sum()),
                  "first_origin": panel.dates[w.origin_idx.min()].date(),
                  "last_origin": panel.dates[w.origin_idx.max()].date()} for k, (w, _) in W.items()}).T
"""

CELL_TRAIN = r"""
# Stage 1: fit on TRAIN only, early stopping on daily-origin validation (masked L1 on y/scale)
TRAIN_KW = dict(epochs=DL["epochs_max"], patience=DL["patience"], batch=DL["batch_size"], lr=DL["lr"],
                weight_decay=DL["weight_decay"], hidden=DL["hidden"])
n_atm = len(panel.atm_ids)
stage1, tune = {}, []
for kind in DL["models"]:
    t = time.time()
    ens = DeepEnsemble(kind, n_atm, n_seeds=DL["n_seeds"], seed=SEED, **TRAIN_KW).fit(W["train"][0], W["val_daily"][0])
    stage1[kind] = ens
    w, pairs = W["val"]
    val_fc = to_long(F["val"], kind, predictions_to_frame(F["val"], pairs, ens.predict(w)))
    for k, info in enumerate(ens.infos):
        tune.append({"model": kind, "seed": SEED + k, "best_epoch": info["best_epoch"],
                     "epochs_run": info["epochs_run"], "best_val_l1": info["best_val_l1"],
                     "sec": round(info["sec"], 1), "device": info["device"]})
    print(f"{kind}: ensemble val WAPE {metric_table(val_fc)['WAPE'].iloc[0]:.2f}%  ({time.time() - t:.0f}s)")
tune = pd.DataFrame(tune)
EPOCHS = tune.groupby("model")["best_epoch"].median().astype(int).clip(lower=1).to_dict()
print("refit epochs:", EPOCHS)
tune.round(4)
"""

CELL_CURVES = r"""
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, len(DL["models"]), figsize=(7 * len(DL["models"]), 4), squeeze=False)
for ax, kind in zip(axes[0], DL["models"]):
    for k, info in enumerate(stage1[kind].infos):
        ax.plot(info["history"]["train"], color=f"C{k}", lw=1, label=f"train seed {SEED + k}")
        ax.plot(info["history"]["val"], color=f"C{k}", lw=1.8, ls="--", label=f"val seed {SEED + k}")
        ax.axvline(info["best_epoch"] - 1, color=f"C{k}", ls=":", lw=0.8)
    ax.set(title=f"{kind.upper()} learning curves (masked L1 on y/scale)", xlabel="epoch", ylabel="L1")
    ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(P.figures / "m3b_learning_curves.png", dpi=130); plt.show()
"""

CELL_REFIT = r"""
# Stage 2: refit on TRAIN+VALIDATION for the median best epoch (no early stopping) -> backtest
final = {}
for kind in DL["models"]:
    t = time.time()
    final[kind] = DeepEnsemble(kind, n_atm, n_seeds=DL["n_seeds"], seed=SEED, **TRAIN_KW).fit(
        W["trainval"][0], refit_from=stage1[kind])      # each seed: its best epoch + its LR schedule
    print(f"{kind}: refit {EPOCHS[kind]} epochs x {DL['n_seeds']} seeds in {time.time() - t:.0f}s")

def dl_forecasts(models, key):
    w, pairs = W[key]; X = {**F, **HF}[key]
    out = [to_long(X, kind, predictions_to_frame(X, pairs, m.predict(w))) for kind, m in models.items()]
    fc = pd.concat(out, ignore_index=True)
    fc["is_network"] = fc["atm_id"].isin(NET_IDS); fc["is_christmas"] = christmas_mask(fc, CFG)
    return fc

fc_dl = dl_forecasts(final, "backtest"); fcd_dl = dl_forecasts(final, "backtest_daily")
fc_dl.groupby("model").size()
"""

CELL_COMPARE = r"""
# Compare with notebook 03 (ML + statistical models) when its output is attached
from src.utils.config import find_artifact
try:
    fc_ml = pd.read_parquet(find_artifact(P, "forecasts.parquet"))
    fcd_ml = pd.read_parquet(find_artifact(P, "forecasts_backtest_daily.parquet"))
    HAVE_ML = True
except FileNotFoundError as e:
    print("notebook 03 output not attached -> DL-only tables:", e); HAVE_ML = False

def add_ensemble(fc_all):
    # simple average XGBoost + LSTM (point forecasts)
    k = ["atm_id", "origin_date", "target_date", "horizon"]
    a = fc_all[fc_all["model"] == "xgboost"].set_index(k)
    b = fc_all[fc_all["model"] == "lstm"].set_index(k)["mean"]
    e = a.copy(); e["mean"] = (a["mean"] + b.reindex(a.index)) / 2
    e["p50"] = e["mean"]; e["p80"] = np.nan; e["p90"] = np.nan; e["model"] = "ens_xgb_lstm"
    return pd.concat([fc_all, e.reset_index()], ignore_index=True)

cols = ["atm_id", "origin_date", "target_date", "horizon", "model", "p50", "p80", "p90", "mean",
        "y_target", "y_obs", "is_network", "is_christmas"]
if HAVE_ML:
    keep = ["seasonal_naive", "dow_mean_8w", "linear_ols", "ridge", "knn", "decision_tree", "svr",
            "random_forest", "xgboost", "sarima", "ets"]
    fc_all = add_ensemble(pd.concat([fc_ml[fc_ml["model"].isin(keep)][cols], fc_dl[cols]], ignore_index=True))
    fcd_all = add_ensemble(pd.concat([fcd_ml[fcd_ml["model"].isin(keep)][cols], fcd_dl[cols]], ignore_index=True))
else:
    fc_all, fcd_all = fc_dl[cols], fcd_dl[cols]
stat = fc_all["model"].isin(["sarima", "ets"])
views = {"all_111": fc_all[~stat], "all_111_ex_xmas": fc_all[~stat & ~fc_all["is_christmas"]],
         "network_20": fc_all[fc_all["is_network"]],
         "network_20_ex_xmas": fc_all[fc_all["is_network"] & ~fc_all["is_christmas"]],
         "all_111_daily_origins": fcd_all,
         # origins whose 56-day input window no longer contains Christmas/New Year
         "all_111_clean_origins": fc_all[~stat & (fc_all["origin_date"] >= pd.Timestamp("1998-02-01"))]}
overall = pd.concat([metric_table(v).assign(view=k) for k, v in views.items()])
wape = overall.pivot(index="model", columns="view", values="WAPE").round(2).sort_values("all_111")
wape
"""

CELL_HORIZON = r"""
by_h = metric_table(fcd_all, ["horizon"])
by_origin = metric_table(fc_all[fc_all["is_network"]], ["origin_date"])
fig, axes = plt.subplots(1, 2, figsize=(15, 4))
show = [m for m in ["seasonal_naive", "ridge", "xgboost", "random_forest", "lstm", "tcn", "ens_xgb_lstm"]
        if m in set(by_h["model"])]
by_h[by_h["model"].isin(show)].pivot(index="horizon", columns="model", values="WAPE").plot(marker="o", ax=axes[0])
axes[0].set(title="WAPE by horizon (daily origins, 111 ATM)", ylabel="WAPE %")
bo = by_origin[by_origin["model"].isin(show)].pivot(index="origin_date", columns="model", values="WAPE")
bo.index = pd.to_datetime(bo.index).date
bo.plot(marker="o", ax=axes[1]); axes[1].set(title="WAPE by origin (network 20)", ylabel="WAPE %")
axes[1].tick_params(axis="x", rotation=45)
fig.tight_layout(); fig.savefig(P.figures / "m3b_dl_vs_ml.png", dpi=130); plt.show()
by_h[by_h["model"].isin(show)].pivot(index="horizon", columns="model", values="WAPE").round(2)
"""

CELL_SIG = r"""
R = CFG["backtest"]["bootstrap_reps"]
pairs = [(d, b) for d in DL["models"] for b in (["seasonal_naive", "ridge", "xgboost"] if HAVE_ML else [])]
if HAVE_ML:
    pairs += [("ens_xgb_lstm", "xgboost"), ("lstm", "tcn")]
boot = pd.DataFrame([bootstrap_wape_diff(fc_all, a, b, R, SEED) for a, b in pairs]) if pairs else pd.DataFrame()
dm = pd.DataFrame([diebold_mariano(fc_all, a, b) | {"backtest": "weekly"} for a, b in pairs]
                  + [diebold_mariano(fcd_all, a, b) | {"backtest": "daily"} for a, b in pairs]) if pairs else pd.DataFrame()
from src.forecasting.metrics import sign_flip_test, holm
if len(boot):
    sf_ = pd.DataFrame([sign_flip_test(fc_all, a, b) for a, b in pairs])
    boot["p_holm"] = holm(boot["p_value"])
    boot["origins_a_better"] = sf_["origins_a_better"].to_numpy()
    boot["p_signflip"] = sf_["p_value"].to_numpy(); boot["p_signflip_holm"] = holm(sf_["p_value"])
    dm["p_holm"] = dm.groupby("backtest")["p_value"].transform(lambda v: holm(v.to_numpy()))
display(boot.round(4)); dm.round(4)
"""

CELL_HOLDOUT = r"""
# Stage 3: refit on all data up to the end of the backtest -> daily forecasts for simulation_holdout
assert HF["fullfit"]["target_date"].max() <= pd.Timestamp(CFG["splits"]["test_backtest"]["end"])
hold = {}
for kind in DL["models"]:
    t = time.time()
    hold[kind] = DeepEnsemble(kind, n_atm, n_seeds=DL["n_seeds"], seed=SEED, **TRAIN_KW).fit(
        W["fullfit"][0], refit_from=stage1[kind])
    print(f"{kind}: holdout refit in {time.time() - t:.0f}s")
fh_dl = dl_forecasts(hold, "holdout")
try:
    fh_ml = pd.read_parquet(find_artifact(P, "forecasts_holdout.parquet"))
    fh_dl = add_ensemble(pd.concat([fh_ml[fh_ml["model"] == "xgboost"][cols], fh_dl[cols]], ignore_index=True))
    fh_dl = fh_dl[fh_dl["model"] != "xgboost"]
except FileNotFoundError:
    pass
assert fh_dl["origin_date"].min() >= pd.Timestamp(CFG["splits"]["test_backtest"]["end"])
metric_table(fh_dl[fh_dl["is_network"]]).round(2)
"""

CELL_SAVE = r"""
T = P.tables
fcd_save = fcd_all[fcd_all["model"].isin(DL["models"] + ["ens_xgb_lstm"])]
fc_all[cols].to_parquet(P.out / "forecasts_backtest_with_dl.parquet", index=False)
fcd_save[cols].to_parquet(P.out / CFG["simulation"]["dl_residual_file"], index=False)
fh_dl[cols].to_parquet(P.out / CFG["simulation"]["dl_forecast_file"], index=False)
for kind, m in hold.items():
    torch.save([net.state_dict() for net in m.models], P.out / f"model_{kind}_holdout.pt")
tune.to_csv(T / "m3b_dl_tuning.csv", index=False)
overall.to_csv(T / "m3b_backtest_overall.csv", index=False)
wape.to_csv(T / "m3b_wape_summary.csv")
by_h.to_csv(T / "m3b_backtest_by_horizon.csv", index=False)
by_origin.to_csv(T / "m3b_backtest_by_origin_network.csv", index=False)
if len(boot): boot.to_csv(T / "m3b_bootstrap_wape.csv", index=False)
if len(dm): dm.to_csv(T / "m3b_diebold_mariano.csv", index=False)
"""


def make_nb03b(SETUP: str, LOAD: str, SUMMARY: str) -> list:
    return [
        ("md", "# 03b — Deep learning: LSTM & TCN (PyTorch, GPU)\n"
               "Hai mạng **global** (một mạng cho cả 111 ATM) dự báo trực tiếp 7 ngày, dùng **cùng tập thông tin** với "
               "XGBoost: cửa sổ 56 ngày lịch sử kết thúc tại ngày gốc `t0` (chia cho mean 28 ngày), cờ quan sát, thứ trong tuần, "
               "lịch của 7 ngày mục tiêu, embedding ATM. Mạng học **phần hiệu chỉnh** trên nền trung bình 4 tuần cùng thứ.\n\n"
               "| Mạng | Kiến trúc |\n|---|---|\n"
               "| **LSTM** | 2 lớp LSTM (64) đọc chuỗi 56 ngày → trạng thái cuối + embedding ATM + lịch 7 ngày → MLP → 7 đầu ra |\n"
               "| **TCN** | 5 khối tích chập nhân quả giãn (dilation 1–16, receptive field 125 ngày) → như trên |\n\n"
               "Huấn luyện: masked L1 trên y/scale (≈ WAPE), AdamW, early stopping trên validation (origin hằng ngày), "
               "**ensemble 3 seed** mỗi kiến trúc. Fit lại trên train+validation với số epoch tốt nhất → backtest 12 origin "
               "(cùng khung với notebook 02–03) → fit lại đến hết backtest → dự báo cho `simulation_holdout` (input của 04b).\n\n"
               "**Kaggle:** bật GPU; gắn output của notebook 03 để so sánh với XGBoost/RF và tạo ensemble XGB + LSTM."),
        ("code", TORCH_FIRST),
        ("code", SETUP),
        ("code", LOAD),
        ("code", CELL_TESTS),
        ("md", "## 1. Windows (one per ATM × origin)"),
        ("code", CELL_FRAMES),
        ("md", "## 2. Train on train, early-stop on validation (3 seeds per architecture)"),
        ("code", CELL_TRAIN),
        ("code", CELL_CURVES),
        ("md", "## 3. Refit on train + validation → rolling-origin backtest"),
        ("code", CELL_REFIT),
        ("md", "## 4. DL vs ML vs statistical models (same backtest)"),
        ("code", CELL_COMPARE),
        ("code", CELL_HORIZON),
        ("md", "## 5. Significance (paired bootstrap over origins, Diebold–Mariano)"),
        ("code", CELL_SIG),
        ("md", "## 6. Refit up to the backtest end → forecasts for the simulation holdout"),
        ("code", CELL_HOLDOUT),
        ("md", "## 7. Save artifacts"),
        ("code", CELL_SAVE),
        ("code", SUMMARY),
    ]
