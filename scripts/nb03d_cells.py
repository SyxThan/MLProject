"""Cells of notebook 03d — classification side task (demand-spike days). Imported by build_notebooks.py."""

FRAMES = r"""
import subprocess
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                    *[str(CODE_ROOT / "tests" / f) for f in ("test_leakage.py", "test_spike.py")]],
                   capture_output=True, text=True, cwd=str(CODE_ROOT))
print(r.stdout[-300:]); assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
import matplotlib.pyplot as plt
from sklearn import metrics as skm
from src.forecasting.backtest import Panel, stage_frames
from src.forecasting.clusters import profile_clusters
from src.forecasting.models import add_static
from src.forecasting.spike import (spike_frame, make_classifiers, fit_classifier, classification_report_row,
                                   choose_threshold)
SP = CFG["spike"]
panel = Panel.from_long(df, cal)
clusters = profile_clusters(df, CFG["splits"]["train"]["end"], CFG["forecasting"]["n_demand_clusters"], SEED)
F = {k: add_static(v, clusters, panel.atm_ids) for k, v in stage_frames(panel, CFG).items()}
sets = {"train": spike_frame(F["train"], SP["ratio"]), "validation": spike_frame(F["val_daily"], SP["ratio"]),
        "test": spike_frame(F["backtest_daily"], SP["ratio"])}
pd.DataFrame({k: {"rows": len(y), "spike_rate_%": round(100 * y.mean(), 2)} for k, (D, y) in sets.items()}).T
"""

TRAIN = r"""
# Fit every classifier on TRAIN; tune the decision threshold on VALIDATION; report TEST once.
Dtr, ytr = sets["train"]; Dva, yva = sets["validation"]; Dte, yte = sets["test"]
clfs = make_classifiers(SEED, SP["svm_rows"])
if os.environ.get("ATM_SMOKE"):
    clfs = {k: clfs[k] for k in ("logistic_regression", "gaussian_nb")}; print("SMOKE MODE")
probs, thr, fitted = {}, {}, {}
for name, (est, max_rows) in clfs.items():
    t = time.time()
    fitted[name] = fit_classifier(est, Dtr, ytr, max_rows, SEED)
    probs[name] = {"validation": fitted[name].predict_proba(Dva.to_numpy())[:, 1],
                   "test": fitted[name].predict_proba(Dte.to_numpy())[:, 1]}
    thr[name] = choose_threshold(yva, probs[name]["validation"], SP["cost_fn"], SP["cost_fp"])
    print(f"{name}: {time.time() - t:.0f}s  thresholds {thr[name]}", flush=True)
# baselines: majority class (accuracy paradox) and a seasonal rule (spike if past spike rate high)
probs["majority_class"] = {s: np.zeros(len(y)) for s, y in (("validation", yva), ("test", yte))}
thr["majority_class"] = {"thr_f1": 0.5, "thr_cost": 0.5}
rows = []
for name, pr in probs.items():
    for rule in ("thr_f1", "thr_cost"):
        r_ = classification_report_row(yte, pr["test"], thr[name][rule]) if name != "majority_class" else \
             {**classification_report_row(yte, pr["test"] + 1e-9, 0.5), "roc_auc": 0.5, "pr_auc": yte.mean()}
        rows.append({"model": name, "threshold_rule": rule, **r_})
cls_test = pd.DataFrame(rows)
cls_test.round(3)
"""

CURVES = r"""
show = [m for m in probs if m != "majority_class"]
fig, ax = plt.subplots(1, 3, figsize=(17, 4.4))
for m in show:
    p = probs[m]["test"]
    fpr, tpr, _ = skm.roc_curve(yte, p); prec, rec, _ = skm.precision_recall_curve(yte, p)
    ax[0].plot(fpr, tpr, label=f"{m} (AUC {skm.roc_auc_score(yte, p):.3f})")
    ax[1].plot(rec, prec, label=f"{m} (AP {skm.average_precision_score(yte, p):.3f})")
    from sklearn.calibration import calibration_curve
    fr, mp = calibration_curve(yte, p, n_bins=10, strategy="quantile")
    ax[2].plot(mp, fr, "o-", label=m)
ax[0].plot([0, 1], [0, 1], "k:"); ax[0].set(title="ROC (test)", xlabel="FPR", ylabel="TPR")
ax[1].axhline(yte.mean(), c="k", ls=":"); ax[1].set(title="Precision–Recall (test)", xlabel="recall", ylabel="precision")
ax[2].plot([0, 1], [0, 1], "k:"); ax[2].set(title="Calibration (reliability)", xlabel="predicted P(spike)", ylabel="observed rate")
for a in ax: a.legend(fontsize=7)
fig.tight_layout(); fig.savefig(P.figures / "m3d_roc_pr_calibration.png", dpi=130); plt.show()
"""

CONFUSION = r"""
best = cls_test[cls_test["threshold_rule"] == "thr_cost"].sort_values("pr_auc", ascending=False).iloc[0]["model"]
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for a, rule in zip(ax, ("thr_f1", "thr_cost")):
    t_ = thr[best][rule]; yhat = (probs[best]["test"] >= t_).astype(int)
    skm.ConfusionMatrixDisplay(skm.confusion_matrix(yte, yhat), display_labels=["normal", "spike"]).plot(ax=a, colorbar=False)
    a.set_title(f"{best}, {rule} = {t_:.2f}")
fig.tight_layout(); fig.savefig(P.figures / "m3d_confusion_matrix.png", dpi=130); plt.show()
# Logistic regression: coefficients -> odds ratios (interpretability, Slide3)
lr = fitted["logistic_regression"][-1]
coef = pd.Series(lr.coef_[0], index=Dtr.columns).sort_values()
odds = pd.DataFrame({"coef_std_units": coef, "odds_ratio_per_sd": np.exp(coef)})
display(pd.concat([odds.head(6), odds.tail(6)]).round(3))
print("best model by PR-AUC:", best)
"""

SAVE = r"""
T = P.tables
cls_test.to_csv(T / "m3d_classification_test.csv", index=False)
pd.DataFrame(thr).T.to_csv(T / "m3d_thresholds_validation.csv")
odds.to_csv(T / "m3d_logistic_odds_ratios.csv")
pd.DataFrame({k: {"rows": len(y), "spike_rate": y.mean()} for k, (D, y) in sets.items()}).T.to_csv(T / "m3d_class_balance.csv")
"""


def make_nb03d(SETUP: str, LOAD: str, SUMMARY: str) -> list:
    return [
        ("md", "# 03d — Bài toán phân lớp phụ: dự báo *ngày nhu cầu đột biến*\n"
               "Nhãn **y = 1** nếu nhu cầu ngày mục tiêu > 1.3 × trung bình 8 tuần cùng thứ (chỉ dùng dữ liệu ≤ t0). "
               "Ý nghĩa vận hành: cảnh báo ATM-ngày cần thêm tiền ngoài dự báo điểm.\n\n"
               "Mô hình của môn học: **hồi quy logistic** (Slide3), **Gaussian Naive Bayes** (Slide5), "
               "**SVM kernel RBF** (Slide7), **cây quyết định / Random Forest** (Slide6). Đánh giá đúng slide "
               "*Đánh giá mô hình*: train → chọn ngưỡng trên validation → báo cáo test **một lần**; ma trận nhầm lẫn, "
               "Precision/Recall/F1, ROC-AUC, PR-AUC (dữ liệu mất cân bằng), Brier score, đường calibration; "
               "ngưỡng theo F1 và theo chi phí (bỏ sót đột biến đắt hơn báo động giả)."),
        ("code", SETUP), ("code", LOAD), ("code", FRAMES),
        ("md", "## 1. Train, choose thresholds on validation, test once"), ("code", TRAIN),
        ("md", "## 2. ROC, Precision–Recall, calibration"), ("code", CURVES),
        ("md", "## 3. Confusion matrix & logistic-regression odds ratios"), ("code", CONFUSION),
        ("md", "## 4. Save"), ("code", SAVE), ("code", SUMMARY),
    ]
