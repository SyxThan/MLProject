"""Generate docs/KetQua_Kaggle.md (final results) directly from reports/tables/*.csv,
so every number in it comes from the Kaggle run, not from hand-typing.
Usage: python scripts/make_results_md.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "reports" / "tables"
OUT = ROOT / "docs" / "KetQua_Kaggle.md"
POL = ["P1", "P2", "P3", "P4", "Pstar", "P2d", "P3d"]


def md(df: pd.DataFrame, fmt: str = "{:.2f}") -> str:
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else fmt.format(v))
    head = "| " + " | ".join(map(str, d.columns)) + " |"
    sep = "|" + "---|" * len(d.columns)
    rows = ["| " + " | ".join(map(str, r)) + " |" for r in d.itertuples(index=False)]
    return "\n".join([head, sep, *rows])


def read(name: str, **kw) -> pd.DataFrame:
    d = pd.read_csv(T / f"{name}.csv", **kw)
    if d.columns[0].startswith("Unnamed"):
        d = d.rename(columns={d.columns[0]: ""})
    return d


def section(parts: list, title: str, df: pd.DataFrame, fmt: str = "{:.2f}") -> None:
    parts += [title + "\n", md(df, fmt), "\n"]


def forecasting(parts: list) -> None:
    parts.append("## 1. Dự báo nhu cầu (hồi quy)\n")
    section(parts, "**1.1 WAPE % trên tập kiểm tra (backtest), mọi mô hình:**",
            read("m3b_wape_summary").rename(columns={"": "model"}))
    section(parts, "**1.2 Chẩn đoán quá khớp — WAPE % train / CV (4 fold) / test:**", read("m3_fit_diagnosis"))
    x = read("m3_xgb_tuning")
    cols = ["max_depth", "min_child_weight", "subsample", "colsample_bytree", "learning_rate",
            "n_estimators", "use_atm", "cv_wape", "cv_sd", "train_wape"]
    section(parts, "**1.3 XGBoost — random search trên time-series CV (sắp theo CV WAPE):**", x[cols])
    section(parts, "**RF — grid search:**", read("m3_rf_tuning")[
        ["max_features", "min_samples_leaf", "cv_wape", "cv_sd", "train_wape"]])
    for m, p in [("ridge", "alpha"), ("knn", "k"), ("decision_tree", "max_depth"), ("svr", "C")]:
        v = read(f"m3_validation_curve_{m}")[[p, "cv_wape", "cv_sd", "train_wape"]].sort_values(p)
        section(parts, f"**Validation curve — {m} ({p}):**", v)
    b = read("m3_bootstrap_wape")
    section(parts, "**1.4 Kiểm định: XGBoost so với từng mô hình (ΔWAPE = A − B; âm = A tốt hơn):**",
            b[["model_a", "model_b", "wape_diff", "ci_low", "ci_high", "p_value", "p_holm",
               "origins_a_better", "p_signflip", "p_signflip_holm"]], "{:.4f}")
    d = read("m3_diebold_mariano")
    section(parts, "**Diebold–Mariano (gộp horizon, có hiệu chỉnh HLN, Holm):**",
            d[["view", "model_a", "model_b", "DM_stat", "p_value", "p_holm"]], "{:.4f}")
    section(parts, "**1.5 Deep Learning — huấn luyện (early stopping theo validation):**", read("m3b_dl_tuning"))
    b = read("m3b_bootstrap_wape")
    section(parts, "**Kiểm định DL:**", b[["model_a", "model_b", "wape_diff", "ci_low", "ci_high", "p_value",
                                           "p_holm", "origins_a_better", "p_signflip_holm"]], "{:.4f}")
    d = read("m3b_diebold_mariano")
    section(parts, "**Diebold–Mariano cho DL:**",
            d[["backtest", "model_a", "model_b", "DM_stat", "p_value", "p_holm"]], "{:.4f}")
    h = read("m3b_backtest_by_horizon")
    h = h.pivot(index="model", columns="horizon", values="WAPE").reset_index()
    h.columns = [str(c) if c == "model" else f"h={c}" for c in h.columns]
    section(parts, "**WAPE % theo horizon (origin hằng ngày):**", h)
    o = read("m3b_backtest_by_origin_network")
    o = o[o.model.isin(["seasonal_naive", "ridge", "random_forest", "xgboost", "lstm", "tcn"])]
    o = o.pivot(index="origin_date", columns="model", values="WAPE").reset_index()
    section(parts, "**WAPE % theo origin (mạng lưới 20 ATM):**", o, "{:.1f}")
    q = read("m3_quantile_overall")
    section(parts, "**1.6 Dự báo phân vị (độ phủ lý tưởng 0.5 / 0.8 / 0.9):**",
            q[["view", "model", "coverage_0.5", "coverage_0.8", "coverage_0.9", "sPinball_0.5%",
               "sPinball_0.8%", "sPinball_0.9%"]], "{:.3f}")


def assessment(parts: list) -> None:
    parts.append("## 2. Đánh giá mô hình (notebook 03c)\n")
    section(parts, "**2.1 Ablation nhóm feature (XGBoost, time-series CV; delta > 0 = bỏ nhóm làm tệ hơn):**",
            read("m3c_feature_ablation")[["feature_set", "cv_wape", "cv_sd", "train_wape", "delta_vs_full"]], "{:.3f}")
    g = read("m3_shap_by_group")
    g.columns = ["nhóm feature", "tỷ trọng mean|SHAP| %"]
    section(parts, "**SHAP theo nhóm feature (XGBoost):**", g, "{:.1f}")
    section(parts, "**2.2 Learning curve (WAPE % train / validation theo cỡ tập train):**",
            read("m3c_learning_curves"))
    section(parts, "**2.3 Gradient descent tự cài so với nghiệm đóng (hồi quy tuyến tính):**",
            read("m3c_gradient_descent"), "{:.4g}")
    section(parts, "**2.4 Chọn k cho K-Means:**", read("m3c_kmeans_k"), "{:.4f}")
    section(parts, "**2.5 Kiểm chứng dời lịch +1 ngày (CV trên train/validation):**",
            read("m3c_date_offset_check")[["date_offset_days", "cv_wape", "cv_sd", "fold_1", "fold_2",
                                           "fold_3", "fold_4"]])
    section(parts, "**2.6 Thống kê phần dư chuẩn hóa (XGBoost, validation):**", read("m3c_residual_stats"), "{:.4f}")


def classification(parts: list) -> None:
    parts.append("## 3. Bài toán phân lớp phụ — ngày nhu cầu đột biến (notebook 03d)\n")
    section(parts, "**Tỷ lệ lớp dương:**", read("m3d_class_balance"), "{:.4f}")
    section(parts, "**Ngưỡng chọn trên validation:**", read("m3d_thresholds_validation"), "{:.3f}")
    c = read("m3d_classification_test")
    section(parts, "**Kết quả trên tập kiểm tra:**",
            c[["model", "threshold_rule", "threshold", "accuracy", "precision", "recall", "f1", "roc_auc",
               "pr_auc", "brier", "tp", "fp", "fn", "tn"]], "{:.3f}")
    or_ = read("m3d_logistic_odds_ratios")
    or_ = pd.concat([or_.head(6), or_.tail(6)])
    section(parts, "**Hồi quy logistic — odds ratio theo 1 độ lệch chuẩn (6 nhỏ nhất, 6 lớn nhất):**", or_, "{:.3f}")


def operations(parts: list) -> None:
    m = read("m4_main_all_runs")
    parts.append("## 4. RQ2 — Mô phỏng vận hành 70 ngày holdout (trung bình 5 seed)\n")
    for metric, title in [("total_cost", "Tổng chi phí"), ("service_level_%", "Service level %"),
                          ("avg_idle_cash_network", "Tiền nhàn rỗi TB của mạng lưới"),
                          ("stockout_atm_days", "Số ATM-ngày thiếu tiền"), ("visits", "Số lượt tiếp quỹ")]:
        t = m.groupby(["scenario", "policy"])[metric].mean().unstack()[POL].reset_index()
        section(parts, f"**{title}:**", t, "{:.2f}" if metric == "service_level_%" else "{:.1f}")
    s1 = m[m.scenario == "S1"].groupby("policy")[["holding_cost", "shortage_cost", "fixed_cost",
                                                   "total_cost"]].mean().reindex(POL).reset_index()
    section(parts, "**Cơ cấu chi phí ở S1:**", s1, "{:.1f}")
    s = pd.read_csv(T / "m4_savings.csv", header=[0, 1], index_col=0)
    s.columns = [f"{a} ({b})" for a, b in s.columns]
    section(parts, "**Tiết kiệm của P4 (so theo cặp từng seed, %):**", s.reset_index())
    section(parts, "**Chất lượng giải MILP:**", read("m4_solver"))
    section(parts, "**Phân bổ một kỳ — quét ngân sách:**", read("m4_budget_sweep"), "{:.3f}")

    parts.append("## 5. Độ nhạy (S1, 1 seed; hàng = p/h, cột = f)\n")
    section(parts, "**Tinh chỉnh ROP trên giai đoạn kiểm tra (P2, P3; S1):**", read("m4_rop_tuning_best"), "{:.2f}")
    section(parts, "**Kiểm tra service_quantile của P4 trên giai đoạn kiểm tra:**", read("m4_q_tuning"), "{:.2f}")
    section(parts, "**Tiết kiệm P4 so với P2 đã tinh chỉnh lại theo từng ô (%):**", read("m4_sensitivity_saving_vs_P2"), "{:.1f}")
    section(parts, "**Tiết kiệm P4 so với P2d (ROP mặc định) (%):**", read("m4_sensitivity_saving_vs_P2default"), "{:.1f}")
    section(parts, "**Service level % của P4:**", read("m4_sensitivity_P4_service"), "{:.1f}")
    section(parts, "**Trade-off theo service_quantile (S1, 2 seed):**", read("m4_tradeoff"))

    parts.append("## 6. RQ3 — chất lượng dự báo → chất lượng quyết định (P4, S1, 5 seed)\n")
    r = read("m4_rq3")
    section(parts, "**Mỗi nguồn dự báo dùng residual của chính nó:**",
            r[["source", "WAPE", "buffer_%", "total_cost_mean", "total_cost_std", "service_level_%_mean",
               "avg_idle_cash_network_mean", "visits_mean", "stockout_atm_days_mean"]])
    section(parts, "**Thiết kế 2×2 — residual riêng (own) và residual chung của XGBoost (shared):**",
            read("m4_rq3_2x2"))
    c = read("m4_rq3_correlation")
    c.columns = ["chỉ số", "giá trị"]
    section(parts, "**Tương quan:**", c, "{:.3f}")


def main() -> None:
    parts = ["# Kết quả chính thức (lần chạy trên Kaggle)\n",
             "*Tự sinh bởi `scripts/make_results_md.py` từ `reports/tables/` sau khi kéo output của 8 notebook "
             "trên Kaggle (01, 02, 03, 03b, 03c, 03d, 04a, 04b). Không có số nào được gõ tay. Dữ liệu vận hành là "
             "mô phỏng; đơn vị chi phí là triệu VND mô phỏng.*\n"]
    forecasting(parts)
    assessment(parts)
    classification(parts)
    operations(parts)
    OUT.write_text("\n".join(parts), encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
