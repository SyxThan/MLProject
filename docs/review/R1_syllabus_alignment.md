# R1 — Đối chiếu BTL với đề cương môn Học máy (TS. Nguyễn Xuân Đức)

*Phạm vi rà soát: 8 file slide đã trích text (`course_materials/text/`: Slide1, Slide2, Slide3, Slide4-KNN, Slide5-Prob-model, Slide6-RandomForest, Slide7-SVM, Model-assessment) so với `docs/report/BaoCao_BTL.md`, `docs/M0–M4*.md`, `docs/M3b_deep_learning.md`, `docs/report/Slide_Outline.md`, `src/forecasting/*`, `config/simulation.yaml`, `scripts/build_notebooks.py`, `scripts/nb03b_cells.py`, `tests/`. Rà soát chỉ đọc, không sửa file nào của dự án. Số dòng trích theo phiên bản hiện tại.*

---

## 0. Tóm tắt nhanh

1. **Kỹ thuật đánh giá chống leakage rất tốt**, tốt hơn mức một BTL thường có: chia theo thời gian, test leakage, pipeline chuẩn hóa fit trên train, residual out-of-sample, bootstrap ghép cặp, kiểm định Diebold–Mariano. Đây là điểm mạnh nhất khi đối chiếu với slide *Model-assessment*.
2. **Báo cáo chưa trình bày theo cách một môn ML mong đợi.** Chương 2 (`BaoCao_BTL.md:51-58`) chỉ có lý thuyết multi-step, phân vị, tồn kho, LSTM/TCN, rolling horizon. **Không có dòng nào giải thích** hồi quy tuyến tính/Ridge, cây quyết định, bagging/Random Forest, gradient boosting hay K-Means, trong khi đây chính là các mô hình của môn mà dự án đang dùng. Cũng **không có** phát biểu (T, E, P), loại nhiệm vụ học, quy trình, tách huấn luyện/suy luận (Slide1).
3. **4/7 bài giảng mô hình chưa xuất hiện:** hồi quy logistic (Slide3), KNN (Slide4), mô hình xác suất/MLE/Naive Bayes (Slide5), SVM (Slide7). Cây quyết định đơn (Slide6) và gradient descent (Slide2) chỉ xuất hiện gián tiếp. Toàn bộ **nửa "phân lớp"** của slide đánh giá (ma trận nhầm lẫn, precision/recall/F1, ROC/PR, chọn ngưỡng, hiệu chỉnh xác suất) bị thiếu.
4. **Chẩn đoán khái quát hóa còn thiếu:** không báo cáo sai số trên tập huấn luyện, không có learning curve đúng nghĩa (sai số theo cỡ mẫu), không có validation curve theo độ phức tạp, không phân tích bias–variance. Hình `m3b_learning_curves.png` thực chất là **đường cong mất mát theo epoch**, bị gọi sai tên.
5. **Đề xuất có giá trị cao nhất:** thêm một **bài toán phân lớp phụ "ngày nhu cầu đột biến"** (Logistic Regression + Gaussian Naive Bayes + Linear SVM + cây/RF), đánh giá đúng quy trình Slide3 / Model-assessment. Với ngưỡng 1.3× mức nền cùng thứ, tỷ lệ lớp dương đo được là 9.8% (train), 11.3% (validation), 14.6% (backtest). Sau đó thêm **KNN regressor và Decision Tree** vào bảng backtest, vì chi phí thấp mà phủ được Slide4 và Slide6.

---

## 1. Danh mục đơn vị kiến thức của môn (trích từ slide)

| Bài | Đơn vị kiến thức |
|---|---|
| **Slide1 — Giới thiệu** | Định nghĩa ML (Samuel; Mitchell: T, E, P); khi nào dùng ML; học có giám sát (hồi quy: MAE/RMSE; phân lớp: xác suất + ngưỡng); quy trình 6 bước (thu thập → chia train/val/test → tiền xử lý → huấn luyện → đánh giá → triển khai); học không giám sát (phân cụm, khoảng cách, giảm chiều, phát hiện bất thường); học tăng cường; hệ thống = bài toán + dữ liệu + đặc trưng + mô hình + mất mát + tối ưu hóa; suy luận phải dùng lại phép biến đổi đã học; khái quát hóa, không phải ghi nhớ; rủi ro: rò rỉ, lệch, trôi dữ liệu |
| **Slide2 — Hồi quy tuyến tính** | Mô hình tuyến tính; phần dư; hàm mục tiêu bình phương lồi; gradient descent (cập nhật đồng thời, tốc độ học); dạng ma trận; batch / SGD / mini-batch; chuẩn hóa đặc trưng; đường cong mất mát; phương trình chuẩn (nghiệm đóng); đặc trưng đa thức; MAE, RMSE, R²; biểu đồ phần dư; chia dữ liệu → fit pipeline → đánh giá; Ridge (L2, nghiệm đóng, ảnh hưởng λ); LASSO (L1, nghiệm thưa); chọn OLS/Ridge/LASSO |
| **Slide3 — Hồi quy logistic** | Điểm z = wᵀx + b, sigmoid, ngưỡng τ; log-odds, odds ratio; biên quyết định, đặc trưng đa thức; hàm hợp lý, log-loss (MLE); gradient (p − y)x; điều chuẩn L1/L2 và C; validation curve theo C; chia theo thời điểm dự đoán; pipeline, ColumnTransformer, chống rò rỉ khi chuẩn hóa; GridSearchCV; ma trận nhầm lẫn, precision, recall, F1; chọn ngưỡng theo chi phí trên tập thẩm định; precision@k; ROC-AUC, AP; hiệu chỉnh xác suất (reliability, Brier); class weight; softmax, one-vs-rest |
| **Slide4 — KNN** | Học dựa trên mẫu (lazy); phân lớp/hồi quy KNN; khoảng cách Minkowski / Manhattan / Euclid / Chebyshev / Hamming / cosine; ảnh hưởng thang đo, z-score / min-max chỉ học trên train; trọng số đặc trưng; trọng số theo khoảng cách; chọn k (bias–variance); k cố định so với bán kính; hòa phiếu, mất cân bằng; lời nguyền số chiều; chi phí O(nd), KD/Ball tree; KNN hồi quy không ngoại suy được |
| **Slide5 — Mô hình xác suất** | Bất định trong dữ liệu / tham số / mô hình; xác suất, xác suất có điều kiện, độc lập, độc lập có điều kiện, luật chuỗi, quy tắc tổng/nhân; định lý Bayes (tiên nghiệm, hợp lý, hậu nghiệm); quá trình sinh, biến ẩn, mô hình đồ thị; Gaussian, hỗn hợp Gaussian (GMM); MLE (μ, σ² chia M), MAP, Bayes đầy đủ; phân lớp Gaussian, Gaussian Naive Bayes; EM cho GMM; HMM/LDA/CRF (giới thiệu); suy diễn khó |
| **Slide6 — Cây, RF, Boosting** | Nút / nhánh / lá, xác suất tại lá; entropy, information gain, ID3, gain ratio (C4.5), Gini, CART (chia nhị phân, ngưỡng số); mã hóa thuộc tính phân loại (one-hot, tránh mã thứ tự); CART hồi quy (SSE → trung bình lá); điều kiện dừng, cắt tỉa trước/sau, cost-complexity α; độ sâu ↔ bias/variance; validation curve theo max_depth; mốc so sánh đơn giản; bagging, bootstrap, chọn thuộc tính ngẫu nhiên; Var = ρσ² + (1−ρ)σ²/B; OOB; tinh chỉnh RF; gradient boosting (khớp phần dư, η); boosting với log-loss; XGBoost (max_depth, reg_lambda, gamma, subsample), early stopping trên validation; LightGBM, CatBoost |
| **Slide7 — SVM** | Lề cực đại; siêu phẳng, khoảng cách có dấu; lề hàm số / hình học; lề cứng, lề mềm, biến slack, C; hinge loss; đối ngẫu Lagrange, vector hỗ trợ; kernel trick (tuyến tính, đa thức, RBF, γ); chẩn đoán quá khớp theo γ; GridSearchCV; điểm quyết định không phải xác suất (cần hiệu chỉnh); đa lớp OvO/OvR; LinearSVC / SGD(hinge) cho dữ liệu lớn, chi phí O(m²) |
| **Model-assessment** | Tách lựa chọn mô hình khỏi đánh giá độc lập; vai trò train / validation / test; tiêu chí ngoài độ chính xác (thời gian, bộ nhớ, bền vững, diễn giải, độ phức tạp); MAE / MSE / RMSE; ma trận nhầm lẫn, accuracy, precision, recall, F1; micro/macro; ROC, PR; log-loss; hold-out, phân tầng, chia lặp, K-fold, LOOCV, mean ± SD; chọn mô hình bằng CV (khóa test, định trước độ đo); rò rỉ qua tiền xử lý; quy trình đầy đủ trong từng fold; cấu trúc dữ liệu quyết định cách chia (tương lai → quá khứ học, tương lai xác thực); chọn ngưỡng trên dữ liệu riêng; OOF; phân biệt / hiệu chỉnh; bias–variance; độ phức tạp ↔ lỗi xác thực; learning curve (bias cao / phương sai cao); bootstrap, OOB 0.632; CI bootstrap cho mô hình cố định trên test; hạn chế bootstrap; báo cáo kiểm chứng được (seed, K, B, vai trò tập, giới hạn) |

---

## 2. Bảng bao phủ: đơn vị → trạng thái → bằng chứng → cách sửa

Ký hiệu: **WELL** = USED-WELL, **WEAK** = USED-WEAKLY, **MISS** = MISSING, **N/A** = không cần cho bài toán này.

### 2.1 Slide1 — Định hình bài toán

| Đơn vị | Trạng thái | Bằng chứng | Cách sửa |
|---|---|---|---|
| Định nghĩa ML, Mitchell (T, E, P) | **MISS** | Grep "T, E, P", "Mitchell", "có giám sát", "supervised" trong `docs/` không có kết quả | Thêm §2.0, xem snippet S1 (mục 8) |
| Loại nhiệm vụ (giám sát / không giám sát / tăng cường) | **WEAK** | Có dùng hồi quy có giám sát (`models.py`) và K-Means không giám sát (`clusters.py:285-288`) nhưng không gọi tên; MILP + mô phỏng dễ bị hỏi "có phải RL không?" | Bảng "thành phần → loại nhiệm vụ", snippet S2 |
| Hồi quy và độ đo MAE / RMSE | **WELL** | `metrics.py:167-178` (MAE, RMSE, WAPE, sMAPE, Bias%) | Giải thích vì sao WAPE là độ đo chính (snippet S1) |
| Phân lớp (xác suất + ngưỡng) | **MISS** | Không có mô hình phân lớp | Đề xuất A (mục 3) |
| Quy trình 6 bước | **WEAK** | Có thực tế (notebook 01→04, §3.2 chia tập) nhưng báo cáo không có sơ đồ | Thêm hình quy trình ở §4 hoặc slide 6, snippet S3 |
| Hệ thống = dữ liệu + đặc trưng + mô hình + **mất mát** + **tối ưu hóa** | **WEAK** | Hàm mất mát nằm rải rác: bình phương (XGB, `models.py:99`), pinball (`reg:quantileerror`, `models.py:111`), L1 có mask (DL, `deep.py`), không có bảng tổng hợp | Bảng "mô hình → hàm mất mát → thuật toán tối ưu" (snippet S5) |
| Tách huấn luyện / suy luận, dùng lại phép biến đổi đã học | **WELL trong code, MISS trong báo cáo** | `StandardScaler` trong pipeline Ridge (`models.py:47`); cụm K-Means học trên train (`clusters.py:273`); `scale` = mean 28 ngày quá khứ (`features.py:9, 66`); `holdout_frames` (`backtest.py:170-183`) | Thêm đoạn văn, snippet S3 |
| Khái quát hóa vs ghi nhớ | **WEAK** | Không bảng nào báo WAPE **trên train**; `m3_xgb_tuning.csv` và `m3_rf_tuning.csv` chỉ có `val_WAPE` | Báo cáo train / val / test WAPE cho mọi mô hình (đề xuất F) |
| Rủi ro rò rỉ | **WELL** | `tests/test_leakage.py`, `test_imputation.py`, `test_prepare.py:24`, `test_deep.py:21-45`; bỏ bản NN5 "without missing" vì dùng tương lai (`BaoCao_BTL.md:73`) | Gọi đúng tên "rò rỉ dữ liệu" và trỏ về Slide1 mục 06 |
| Rủi ro lệch / trôi phân phối | **WEAK** | Có nói: validation không có Giáng sinh (`M2:53`), UK 1996–98 không đại diện VN (`BaoCao:293`) nhưng không gọi là *distribution shift* | Thêm 1 đoạn "dịch chuyển phân phối giữa validation và test", snippet S6 |
| Phân cụm, khoảng cách | **WEAK** | K-Means k = 4 cố định (`config/simulation.yaml:56`), không có elbow / silhouette; đã chuẩn hóa profile (`clusters.py:287`) là đúng | Thêm elbow + silhouette cho k ∈ {2..8} (P1) |
| Giảm chiều / bất thường | **MISS** (tùy chọn) | Số 0 được coi là khuyết theo luật (`config:24`) | P2: PCA 2D của profile ATM để minh họa cụm |
| Học tăng cường | **N/A** | — | Một câu: P4 là lập kế hoạch dựa trên mô hình (MPC), không phải RL |

### 2.2 Slide2 — Hồi quy tuyến tính

| Đơn vị | Trạng thái | Bằng chứng | Cách sửa |
|---|---|---|---|
| OLS | **WEAK** | Chỉ có Ridge (`models.py:37-53`); lưới α bắt đầu từ 1.0 (`config:55`), không có α = 0 | Thêm OLS (α = 0) và LASSO vào bảng tuning |
| Hàm mục tiêu bình phương, phần dư | **WEAK** | Không giải thích trong báo cáo | Snippet S5 |
| Gradient descent, tốc độ học, batch/SGD/mini-batch | **WEAK** | Chỉ gián tiếp: AdamW mini-batch cho DL (`deep.py` `train_net`) | Đề xuất E: GD từ đầu trên ma trận thiết kế của Ridge |
| Dạng ma trận, phương trình chuẩn | **MISS** | — | Đề xuất E: so nghiệm `solve(XᵀX + λI, Xᵀy)` với GD và sklearn |
| Chuẩn hóa đặc trưng | **WELL** | `make_pipeline(StandardScaler(), Ridge)` (`models.py:47`); chuẩn hóa target theo `scale` (`features.py:93`) | Giải thích thêm vì sao cây không cần chuẩn hóa, còn KNN/SVM/Ridge thì cần |
| Đường cong mất mát | **WELL nhưng sai tên** | `nb03b_cells.py:60-69` vẽ loss theo epoch, đặt tên "learning curves" | Đổi tên thành "đường cong mất mát theo epoch" (mục 6) |
| Đặc trưng đa thức | **WEAK** | One-hot thứ / horizon / khúc ngày trong tháng (`models.py:25-34`) là một dạng mở rộng cơ sở (basis expansion) | P2: thêm tương tác `dow × horizon` hoặc `days_to_christmas²` cho Ridge, để minh họa "mô hình tuyến tính theo tham số nhưng phi tuyến theo x" |
| MAE, RMSE, **R²** | **WEAK** | Có MAE, RMSE; **không có R²** (`metrics.py:167-178`) | Thêm R² tính trên y/scale. R² trên y gốc bị thổi phồng bởi chênh lệch mức giữa các ATM, cần ghi chú |
| Biểu đồ phần dư | **MISS** | Chỉ có `m2_actual_vs_forecast.png` | Residual vs fitted, residual theo thứ / horizon, histogram + QQ (dẫn sang đề xuất C) |
| Chia dữ liệu → fit pipeline → đánh giá | **WELL** | `backtest.py:132-167` (`stage_frames` có assert ranh giới) | — |
| Ridge: L2, nghiệm đóng, ảnh hưởng λ | **WEAK** | Đã tune α; WAPE gần như không đổi trên α ∈ [1, 1e4] (`m2_ridge_alpha_tuning.csv`, `M2:52`) nhưng không có đường hệ số theo λ, không giải thích bằng bias–variance | Snippet S7: n ≈ 393k ≫ p ≈ 55 nên phương sai ước lượng đã nhỏ, điều chuẩn ít tác dụng |
| LASSO | **MISS** | — | P1/P2: LassoCV, đếm hệ số khác 0, đối chiếu với nhóm SHAP |

### 2.3 Slide3 — Hồi quy logistic và đánh giá phân lớp

| Đơn vị | Trạng thái | Bằng chứng | Cách sửa |
|---|---|---|---|
| Sigmoid, log-odds, quy tắc quyết định | **MISS** | — | Đề xuất A |
| MLE, log-loss, gradient | **MISS** | — | Đề xuất A + snippet S5 |
| Điều chuẩn C, class_weight, validation curve theo C | **MISS** | — | Đề xuất A |
| Ma trận nhầm lẫn, precision, recall, F1 | **MISS** | — | Đề xuất A |
| Chọn ngưỡng theo chi phí trên tập thẩm định | **MISS** (dạng ML); có tương tự ở tầng quyết định | `service_quantile: 0.9` (`config:130`) đóng vai trò "ngưỡng" đánh đổi thiếu tiền và tiền nhàn rỗi | Đề xuất A (τ chọn trên validation); thêm một câu nối `service_quantile` với khái niệm ngưỡng |
| ROC-AUC, AP, precision@k | **MISS** | — | Đề xuất A; precision@k với k = V_max = 5 lượt/ngày (kịch bản S6) |
| Hiệu chỉnh xác suất (reliability, Brier) | **WEAK** | Coverage P50/P80/P90 (`metrics.py:243-260`) chính là hiệu chỉnh của dự báo phân vị, nhưng không được gọi tên | Gọi tên "hiệu chỉnh (calibration) phân vị"; vẽ reliability theo q ∈ {0.1..0.9} |
| Chia theo thời điểm dự đoán | **WELL** | §3.2; `backtest.py:132-167` | — |
| Pipeline chống rò rỉ chuẩn hóa | **WELL** | `models.py:47` | — |

### 2.4 Slide4 — KNN

| Đơn vị | Trạng thái | Bằng chứng | Cách sửa |
|---|---|---|---|
| KNN hồi quy / phân lớp, khoảng cách, k, trọng số, chuẩn hóa, lời nguyền số chiều, không ngoại suy | **MISS** | — | Đề xuất B (KNN regressor trong backtest) và đưa KNN classifier vào đề xuất A |

### 2.5 Slide5 — Mô hình xác suất

| Đơn vị | Trạng thái | Bằng chứng | Cách sửa |
|---|---|---|---|
| Ba nguồn bất định (dữ liệu, tham số, mô hình) | **WEAK** | Có dự báo phân vị (bất định dữ liệu), ensemble 3 seed DL, 5 seed mô phỏng, nhưng không gắn với khung lý thuyết | Snippet S5 |
| Xác suất có điều kiện, dự báo là phân phối p(y \| x) | **WEAK** | Dự báo phân vị là ước lượng p(y \| x) nhưng không phát biểu như vậy | Snippet S5 |
| Gaussian, MLE (σ² chia M) | **MISS** | Conformal dùng phân vị thực nghiệm, phi tham số (`models.py:135-150`) | Đề xuất C: MLE Gaussian theo horizon so với conformal |
| MAP ↔ Ridge | **MISS** | — | Snippet S5: Ridge = MAP với tiên nghiệm w ~ N(0, σ²/λ·I) (Bishop PRML §3.3; ISLR §6.2.2) |
| Phân lớp Gaussian / Gaussian Naive Bayes | **MISS** | — | Đưa GaussianNB vào đề xuất A |
| GMM / EM | **MISS** | — | P2: GMM (chọn K bằng BIC) thay hoặc đối chiếu với K-Means |
| HMM / LDA / CRF | **N/A** | — | — |

### 2.6 Slide6 — Cây quyết định, Random Forest, Boosting

| Đơn vị | Trạng thái | Bằng chứng | Cách sửa |
|---|---|---|---|
| Cây quyết định đơn (CART hồi quy, SSE, ngưỡng) | **WEAK** | Chỉ là base learner bên trong RF/XGB | Đề xuất D: cây đơn max_depth 3–5, xuất luật |
| Điều kiện dừng, cắt tỉa, cost-complexity α | **WEAK** | `min_samples_leaf` (RF), `max_depth`, `min_child_weight` (XGB) có trong lưới (`config:58-67`), nhưng không giải thích | Đề xuất D: `cost_complexity_pruning_path` |
| Độ sâu ↔ bias/variance, validation curve | **MISS** | `m3_xgb_tuning.csv` có 5 cấu hình nhưng không vẽ, không có train error | Đề xuất F |
| **Mã hóa thuộc tính phân loại** | **WEAK, có lỗi nhỏ** | `cluster` (0..3, định danh) đưa vào RF dưới dạng số (`models.py:76, 91`, `to_numpy(float)`) và vào XGB dưới dạng số nguyên. Đây đúng cảnh báo ở Slide6 tr.23 (mã số nguyên áp đặt thứ tự). `atm_cat` cho XGB là categorical, đúng (`models.py:71`) | One-hot `cluster` cho RF, hoặc `astype("category")` cho XGB; ghi chú ảnh hưởng (nhiều khả năng nhỏ, cụm chỉ chiếm ≈5% SHAP) |
| Bagging, bootstrap, chọn thuộc tính ngẫu nhiên | **WELL trong code, MISS trong báo cáo** | `max_features=0.33`, `max_samples=0.3`, 200 cây (`models.py:84-85`) | Snippet S5 |
| Var = ρσ² + (1−ρ)σ²/B | **MISS** | — | Dùng để giải thích vì sao ensemble XGB + LSTM không giúp (`BaoCao:188`) và vì sao RF ≈ XGB (snippet S7) |
| OOB | **MISS** | — | Không nên dùng OOB ở đây; giải thích lý do (snippet S6). Đây là điểm cộng về hiểu biết |
| Gradient boosting (khớp phần dư, η) | **WELL trong code, MISS trong báo cáo** | `learning_rate=0.05` (`config`), XGB | Snippet S5; nối Slide6 tr.60 "đổi hàm mất mát → đổi mục tiêu hiệu chỉnh" với quantile XGB (pinball loss) |
| Early stopping trên validation | **WELL, có lưu ý** | `build_notebooks.py:383` early stopping trên **cùng** tập validation dùng để chọn cấu hình; số cây refit = best_iter × 1.1 (`:401`) | Ghi rõ: val score hơi lạc quan vì dùng 2 lần, nhưng test (backtest) vẫn độc lập. Giải thích hệ số 1.1 (thêm ≈10% dữ liệu khi refit trên train + val) |
| Feature importance | **WELL** | SHAP (`build_notebooks.py:502-509`), `m3_feature_importance.csv` | So sánh SHAP với impurity importance của RF (2 dòng) |
| Mốc so sánh đơn giản | **WELL** | Seasonal Naive, mean cùng thứ (`models.py:14-22`) | — |

### 2.7 Slide7 — SVM

| Đơn vị | Trạng thái | Bằng chứng | Cách sửa |
|---|---|---|---|
| Lề, hinge, C, kernel, γ, vector hỗ trợ, hiệu chỉnh điểm quyết định, chi phí O(m²) | **MISS** | — | LinearSVC / SVC-RBF (lấy mẫu con) trong đề xuất A; SVR / LinearSVR trong đề xuất B |

### 2.8 Model-assessment

| Đơn vị | Trạng thái | Bằng chứng | Cách sửa |
|---|---|---|---|
| Tách chọn mô hình khỏi đánh giá độc lập | **WELL, cần nói rõ** | Tune trên validation → fit lại trên train + val → backtest cố định (`M2:18-21`, `refit_every_origin: false` `config:44`); holdout 70 ngày chỉ dùng cho mô phỏng | **Lưu ý:** backtest còn được dùng để (a) chọn XGBoost làm nguồn cho P4 và (b) hiệu chỉnh lại conformal / residual block cho holdout (`build_notebooks.py:564`; `demand_paths.py:17`). Vậy backtest là *test* của Module 1 nhưng là *calibration* của Module 2–3; holdout mới là test độc lập của cả hệ thống. Phải viết rõ (snippet S4) |
| Bảng vai trò train / val / test (vai trò cho phép, rủi ro) | **WEAK** | `BaoCao:77-83` chỉ có cột "vai trò" | Snippet S4 |
| Tiêu chí ngoài độ chính xác | **WEAK** | Có thời gian (`sec` trong bảng tuning, thời gian GPU ở M3b), SHAP | Bảng tóm tắt: thời gian train, độ trễ dự báo, bộ nhớ (models_m3.pkl 85 MB, RF không lưu), khả năng diễn giải |
| Độ đo hồi quy | **WELL** | MAE, RMSE, WAPE, sMAPE, Bias | Nêu lý do WAPE là độ đo chính *định trước* |
| Độ đo phân lớp | **MISS** | — | Đề xuất A |
| Hold-out / K-fold / LOOCV / chia lặp | **WEAK** | Một hold-out validation duy nhất (8 origin tuần, 56 ngày, **không có Giáng sinh**) | Đề xuất G: CV forward-chaining. Giải thích vì sao K-fold / LOOCV ngẫu nhiên sai với chuỗi thời gian (snippet S6) |
| Tổng hợp CV mean ± SD | **MISS** | — | Đề xuất G |
| Chọn mô hình bằng CV: khóa test, định trước độ đo, lưới ứng viên | **WEAK** | Lưới rất nhỏ: 5 cấu hình XGB, 2 cấu hình RF (`config:58-67`) | Ghi rõ lưới và lý do (chi phí RF 256–350 giây/lần fit); có thể mở rộng lưới XGB |
| Rò rỉ qua tiền xử lý | **WELL** | Test leakage, điền khuyết chỉ dùng quá khứ, chọn mạng lưới chỉ dùng train | Điểm mạnh, nên đưa lên slide |
| Cấu trúc dữ liệu quyết định cách chia | **WELL** | Tương lai để xác thực, origin hằng ngày để tách horizon khỏi thứ (`backtest.py:153-156`) | — |
| Chọn ngưỡng trên dữ liệu riêng | **WEAK** | `service_quantile = 0.9` và `budget_ratio = 1.25` cố định trong config (`:129-130`); trade-off q chạy trên holdout (`config:176`) chỉ để mô tả | Viết rõ: q và B được cố định **trước** khi chạy holdout, đường trade-off không dùng để chọn q |
| OOF | **WELL** (tương đương) | Residual conformal out-of-sample trên `val_daily` (`build_notebooks.py:411-416`); residual block từ backtest | Gọi đúng tên "dự đoán ngoài mẫu (out-of-sample / OOF)" |
| Phân biệt vs hiệu chỉnh | **WEAK** | Coverage + pinball | Gắn khái niệm (mục 2.3) |
| Bias–variance | **MISS** | — | Snippet S7 + đề xuất F |
| Độ phức tạp ↔ lỗi xác thực | **MISS** | — | Đề xuất F (validation curve) |
| Learning curve (sai số theo cỡ train) | **MISS** | Hình `m3b_learning_curves.png` là loss theo epoch | Đề xuất F |
| CI bootstrap cho mô hình cố định | **WELL, có lưu ý** | Bootstrap ghép cặp theo origin, B = 2000 (`metrics.py:197-215`, `config:47`) | Chỉ có 12 đơn vị lấy mẫu nên CI thô; nêu rõ đơn vị lấy mẫu = origin (block) để tôn trọng phụ thuộc. Thêm CI cho **WAPE của từng mô hình**, không chỉ hiệu |
| Hạn chế bootstrap | **MISS** | — | Một câu: 12 origin, origin Giáng sinh chi phối, CI không gồm biến động do tune lại |
| Báo cáo kiểm chứng được | **WELL** phần lớn | Seed 42, B, splits, unit test, tự sinh bảng | Bổ sung bảng ứng viên cấu hình + CV ± SD |
| Kiểm định thống kê (DM) | **WELL** (tự học) | `metrics.py:218-240` (Newey–West) | P2: hiệu chỉnh đa so sánh (Holm), vì có hơn 10 cặp so sánh |

---

## 3. Mô hình của môn chưa dùng: đề xuất cụ thể và xếp hạng

Xếp hạng theo **giá trị cho điểm / công sức**. "Phủ" là các đơn vị kiến thức sẽ chuyển từ MISS sang WELL.

| # | Đề xuất | Phủ slide | Công sức | Giá trị | Ưu tiên |
|---|---|---|---|---|---|
| A | Bài toán phân lớp phụ "ngày nhu cầu đột biến": Logistic Regression + GaussianNB + LinearSVC / SVC-RBF + KNN + cây/RF, đánh giá phân lớp đầy đủ | Slide3 (gần hết), Slide5 (NB), Slide7, Slide4, nửa phân lớp của Model-assessment | 1–1.5 ngày | Rất cao | **P0** |
| B | KNN regressor (+ SVR / LinearSVR) trong cùng backtest | Slide4, Slide7 | 0.5 ngày | Cao | **P0** (KNN), **P1** (SVR) |
| D | Cây quyết định đơn (CART) để diễn giải + cắt tỉa | Slide6 phần cây | 0.3 ngày | Cao | **P0** |
| F | Train error + validation curve + learning curve đúng nghĩa | Model-assessment (bias–variance) | 0.5 ngày | Cao | **P0** |
| C | Mô hình xác suất: MLE Gaussian cho phân vị, so với conformal; Ridge = MAP | Slide5 | 0.5 ngày | Trung bình–cao | **P1** |
| G | CV forward-chaining (có fold chứa Giáng sinh 1996) để chọn siêu tham số, báo mean ± SD | Model-assessment (CV, nested) | 0.5–1 ngày | Trung bình–cao | **P1** |
| E | Hồi quy tuyến tính bằng gradient descent tự viết, so với phương trình chuẩn và sklearn | Slide2 | 0.3 ngày | Trung bình | **P1** |
| — | GMM/EM so với K-Means; elbow/silhouette/BIC chọn k | Slide5, Slide1 | 0.3 ngày | Thấp–trung bình | **P2** (elbow/silhouette: P1) |

### A. Bài toán phân lớp phụ: dự báo "ngày nhu cầu đột biến" (P0)

**Vì sao hợp lý cho đề tài:** khi nhu cầu vượt hẳn mức nền, P4 dễ để ATM thiếu tiền. Một cảnh báo xác suất giúp tổ áp tải ưu tiên ATM khi số lượt có hạn (V_max ở kịch bản S6). Bài toán dùng lại toàn bộ pipeline feature hiện có nên rẻ.

- **Nhãn (không rò rỉ):** `y_spike = 1{ y_target_norm > 1.3 × sdw_mean_8 }`, tức nhu cầu ngày mục tiêu cao hơn ≥ 30% so với TB 8 tuần cùng thứ (mức nền chỉ dùng dữ liệu ≤ t0). Hệ số 1.3 cố định trên train. Tỷ lệ lớp dương đo trên các frame hiện có (`stage_frames`, chỉ dòng `y_obs`): **train 9.8% (393 034 dòng), validation 11.3% (5 990), backtest 14.6% (9 166)**. Đây là bài toán mất cân bằng, đúng ngữ cảnh Slide3.
- **Đặc trưng:** 38 feature hiện có + one-hot `cluster`. Pipeline `StandardScaler → model` fit trên train.
- **Mô hình:**
  1. `LogisticRegression` (L2; chọn C ∈ {0.01, 0.1, 1, 10} trên validation; so với `class_weight="balanced"`; so L1 và L2, đếm hệ số khác 0; diễn giải `exp(w)` là odds ratio trên 1 SD, như Slide3 tr.39);
  2. `GaussianNB` (Slide5; nêu giả định độc lập có điều kiện bị vi phạm vì các lag tương quan mạnh);
  3. `LinearSVC` hoặc `SGDClassifier(loss="hinge")` trên toàn bộ dữ liệu, `SVC(kernel="rbf")` trên mẫu con ≈ 20k dòng (Slide7 tr.43: ma trận kernel O(m²)). Xác suất qua `CalibratedClassifierCV` (Slide7 tr.41: điểm quyết định không phải xác suất);
  4. `KNeighborsClassifier` (mẫu con), `DecisionTreeClassifier`, `RandomForestClassifier` / `XGBClassifier` làm mốc mạnh;
  5. **Mốc "suy từ hồi quy":** P(y > ngưỡng | x) suy từ phân phối residual conformal của XGB. Mốc này nối hồi quy phân vị với phân lớp.
- **Quy trình theo Model-assessment tr.33:** chọn C/γ/k trên train (CV forward-chaining hoặc hold-out validation) → chọn ngưỡng τ trên **validation** theo chi phí `cost = FP + c·FN`. Chọn c từ mô phỏng: một lượt thừa tốn f = 2, còn bỏ sót một ngày đột biến có thể gây thiếu tiền vài chục mVND × p. Cũng có thể dùng ràng buộc recall ≥ 0.8 rồi tối đa precision → **đánh giá một lần trên backtest** với mô hình và τ cố định.
- **Độ đo:** ma trận nhầm lẫn, precision, recall, F1, ROC-AUC, **AP** (vì lớp dương hiếm), log-loss, Brier, reliability diagram (5–10 bin theo quantile), precision@k với k = 5 ATM / ngày trên mạng lưới 20. CI bootstrap theo origin (2000 lần). Báo riêng phần có và không có Giáng sinh.
- **Kết quả kỳ vọng để thảo luận:** logistic có AUC khá nhưng kém cây ở mùa Giáng sinh (phi tuyến); NB hiệu chỉnh kém (xác suất cực đoan do giả định độc lập); SVM cần hiệu chỉnh. Đây là các điểm "đúng giáo trình" để trình bày.
- **Hình / bảng:** `m3c_confusion.png`, `m3c_roc_pr.png`, `m3c_calibration.png`, `m3c_classifier_table.csv`.

Phác thảo code, dùng lại hạ tầng hiện có:

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, average_precision_score, roc_auc_score,
                             log_loss, brier_score_loss, precision_recall_fscore_support)
def spike(X, k=1.3): return (X["y_target_norm"] > k * X["sdw_mean_8"]).astype(int)
cols = feature_columns(F["train"]) + ["cluster"]          # one-hot cluster ở bước thật
tr, va, te = fit_rows(F["train"]), fit_rows(F["val"]), F["backtest"][F["backtest"]["y_obs"]]
grid = {}
for C in [0.01, 0.1, 1, 10]:
    m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)).fit(tr[cols], spike(tr))
    grid[C] = average_precision_score(spike(va), m.predict_proba(va[cols])[:, 1])
# chọn C có AP validation cao nhất → chọn τ theo cost trên validation → đánh giá 1 lần trên te
```

### B. KNN regressor và SVR trong backtest (P0 / P1)

- Viết một wrapper `SkDirect(estimator, cols)` có cùng giao diện `fit(X)` / `predict(X)` như `RidgeDirect` (học `y_target_norm`, nhân lại `scale`). Như vậy mô hình tự động vào `to_long` → `metric_table` → `bootstrap_wape_diff` / `diebold_mariano`.
- **KNN:** dùng tập feature gọn (sdw_1..8, sdw_mean_4/8, rmean_7/28, rstd_28, one-hot thứ, horizon, days_to/since_christmas), qua `StandardScaler`. Chọn k ∈ {5, 10, 20, 50, 100}, `weights` ∈ {uniform, distance}, p ∈ {1, 2} trên validation. Hai thí nghiệm nhỏ đúng Slide4: (i) **bỏ chuẩn hóa** để thấy WAPE tệ đi; (ii) **dùng đủ 38 feature** để thấy lời nguyền số chiều. Nếu chậm, lấy mẫu con 100k dòng train (`algorithm="ball_tree"`).
  - Kỳ vọng: KNN nằm giữa Ridge và RF. Ở Giáng sinh, KNN **không ngoại suy được** ngoài miền giá trị láng giềng (Slide4 tr.29). Đây là điểm thảo luận tốt.
- **SVR:** `LinearSVR` (ε-insensitive, C) trên toàn bộ dữ liệu, hoặc `SVR(kernel="rbf")` trên mẫu con 20k dòng (C, γ, ε). Nêu hinge / ε-insensitive loss và độ phức tạp O(m²).
- Thêm hai dòng vào bảng 5.1 và hai dòng kiểm định (so với XGB và Ridge).

### C. Mô hình xác suất cho phân vị: MLE Gaussian (P1)

- Trên residual chuẩn hóa ngoài mẫu `r = (y − ŷ)/scale` của XGB trên `val_daily` (chính tập đang dùng cho conformal), ước lượng MLE theo từng horizon: μ̂_h = mean(r), σ̂²_h = mean((r − μ̂_h)²) (chia M, đúng Slide5 tr.36). Phân vị tham số: `ŷ_q = ŷ + scale · (μ̂_h + z_q σ̂_h)`.
- So với conformal (phân vị thực nghiệm) về coverage và pinball trên backtest. Vẽ histogram + QQ-plot residual. Nhiều khả năng residual có đuôi dày (Giáng sinh) nên Gaussian sẽ thiếu coverage ở P90. Đây là lập luận định lượng cho việc chọn conformal (phi tham số), thay vì chỉ nói "conformal tốt hơn".
- Mở rộng (tùy chọn): MLE Student-t hoặc log-normal (`scipy.stats.t.fit`). Ghi chú: NN5 không phải dữ liệu đếm (TB 18.45, số thực) nên Poisson / NegBin **không phù hợp**.
- Phần lý thuyết: Ridge = MAP (snippet S5).

### D. Cây quyết định đơn để diễn giải (P0)

- `DecisionTreeRegressor(max_depth ∈ {2..10}, min_samples_leaf=200)` trên `y_target_norm`. Vẽ **validation curve** theo max_depth (train WAPE và val WAPE) để minh họa trực tiếp Slide6 tr.33/40.
- Xuất cây độ sâu 3 bằng `export_text` / `plot_tree` thành luật NẾU–THÌ. Kỳ vọng nhánh đầu là `sdw_mean_8`, sau đó `days_since_christmas` / `days_to_christmas`, khớp với SHAP.
- `cost_complexity_pruning_path` → chọn α trên validation (Slide6 tr.38-39).
- Đưa cây tốt nhất vào bảng backtest. Kỳ vọng: tệ hơn RF rõ rệt. Đây là minh họa trực tiếp cho "bagging giảm phương sai".

### E. Hồi quy tuyến tính bằng gradient descent tự viết (P1)

- Dùng ma trận thiết kế của Ridge (`_design`, `models.py:25-34`), chuẩn hóa. Cài batch GD và mini-batch SGD bằng NumPy với η ∈ {0.001, 0.01, 0.1} và vẽ đường cong mất mát. Thêm một lần chạy **không chuẩn hóa** để thấy hội tụ chậm hoặc phân kỳ (Slide2 tr.14-16).
- So hệ số và WAPE với nghiệm đóng `np.linalg.solve(XᵀX + λI, Xᵀy)` và `sklearn.Ridge`. Ba cách phải trùng nhau đến sai số số học.
- Khoảng 40 dòng code, đặt ở phụ lục hoặc một mục nhỏ trong notebook 02.

### F. Chẩn đoán khái quát hóa (P0)

1. **Train / val / test WAPE** cho Ridge, RF, XGB, DL, đặt trong một bảng.
2. **Validation curve:** XGB theo `max_depth` ∈ {2, 4, 6, 8, 10} (cố định các tham số khác), RF theo `min_samples_leaf`, Ridge theo log α. Vẽ train và val.
3. **Learning curve đúng nghĩa (Model-assessment tr.38-39):** huấn luyện XGB và Ridge trên 10%, 25%, 50%, 100% số origin của train, **lấy phần gần nhất để giữ thứ tự thời gian**, vẽ WAPE train và val theo số dòng huấn luyện. Diễn giải: Ridge có hai đường cao và sát nhau, tức bias cao. XGB có khoảng cách lớn hơn, cho biết thêm dữ liệu (thêm mùa Giáng sinh) có giúp không.
4. Đổi tên hình DL thành "đường cong mất mát theo epoch" (mục 6).

### G. CV cho chuỗi thời gian (forward-chaining) (P1)

- Trong train + validation, tạo 4–5 fold mở rộng dần (expanding window). Mỗi fold xác thực gồm 8 tuần origin. **Đặt một fold quanh Giáng sinh 1996** (origin 1996-12-01 → 1997-01-26, train từ 1996-03 đến trước đó; đủ 56 ngày lịch sử). Cách này sửa đúng điểm yếu đã ghi ở `M2:53` và `M3:139` (validation không có Giáng sinh, nên early stopping dừng sớm ở khoảng 100 cây).
- Có gap = 7 ngày giữa train và val để tránh chồng nhãn (Model-assessment tr.30 "tránh chồng lấn khoảng thời gian nhãn").
- Chọn cấu hình theo **mean WAPE qua các fold**, báo cáo mean ± SD. Refit trên toàn bộ train + val, đánh giá một lần trên backtest. Đây là tương đương "nested" đúng cho chuỗi thời gian: vòng trong chọn trên các fold, vòng ngoài là backtest.
- Chỉ cần làm cho Ridge và XGB; RF quá chậm (256–350 giây/lần fit), ghi rõ lý do.

---

## 4. Thực hành đánh giá so với slide Model-assessment: phần còn thiếu chính xác

| Yêu cầu của slide | Hiện trạng | Thiếu gì, cụ thể |
|---|---|---|
| Tách chọn mô hình / đánh giá (tr.5-6, tr.33) | Đúng ở Module 1 | Chưa ghi rõ backtest có hai vai trò (test M1, calibration M2–M3) và holdout là test hệ thống; chưa có bảng "vai trò cho phép / rủi ro" (snippet S4) |
| CV phù hợp cấu trúc dữ liệu (tr.29-30) | Có rolling-origin, origin hằng ngày | Không có CV nhiều fold để **chọn** mô hình; không giải thích vì sao K-fold / LOOCV / OOB ngẫu nhiên sai với chuỗi thời gian; không có gap chống chồng nhãn ở ranh giới train → val (origin cuối của train có target ≤ train end, đúng, nhưng các cửa sổ feature chồng lấn: cần một câu khẳng định là chấp nhận được vì feature chỉ dùng quá khứ) |
| Mean ± SD qua fold (tr.23-24) | Không | Đề xuất G |
| Chọn bằng CV, lưới định trước (tr.26, tr.46) | Lưới nhỏ, một split | Báo cáo lưới ứng viên; nêu WAPE là độ đo chính định trước |
| Rò rỉ (tr.27-28) | Rất tốt | — (chỉ cần dẫn chiếu tên test trong báo cáo) |
| Ngưỡng trên dữ liệu riêng (tr.31-34) | Không có bài toán phân lớp | Đề xuất A; khẳng định q = 0.9 và B = 1.25 cố định trước holdout |
| Phân biệt vs hiệu chỉnh (tr.35) | Coverage phân vị | Gọi tên "hiệu chỉnh"; reliability theo nhiều mức q |
| Bias–variance (tr.36-37) | Không | Snippet S7 + validation curve |
| Learning curve (tr.38-39) | Không (hình DL đặt sai tên) | Đề xuất F |
| Bootstrap CI mô hình cố định (tr.43, tr.48) | Có cho hiệu WAPE, B = 2000, đơn vị = origin | Thêm CI cho từng mô hình; nêu hạn chế (12 đơn vị, Giáng sinh chi phối, không gồm biến động do tune lại — tr.44) |
| Báo cáo kiểm chứng (tr.50) | Tốt | Thêm bảng ứng viên + seed + số fold + B ở một chỗ (Phụ lục A) |
| Tiêu chí ngoài độ chính xác (tr.7) | Rải rác | Một bảng: thời gian train, thời gian suy luận, kích thước mô hình, khả năng diễn giải, độ bền với Giáng sinh |

---

## 5. Định hình bài toán theo Slide1

Báo cáo hiện **không** có (T, E, P), không nêu loại nhiệm vụ, không có sơ đồ quy trình, không có đoạn tách huấn luyện / suy luận. Code đã làm đúng các điều này nên chỉ cần viết ra. Văn bản đề xuất ở snippet S1–S3 (mục 8). Nên đặt ở đầu Chương 2 (mục mới §2.0) và một slide sau slide 2 trong `Slide_Outline.md`.

---

## 6. Thuật ngữ / khái niệm sai hoặc không chuẩn

| # | Vị trí | Vấn đề | Đề xuất |
|---|---|---|---|
| 1 | `scripts/nb03b_cells.py:67`, tên file `m3b_learning_curves.png`, `BaoCao_BTL.md:275`, `M3b:3` | "Learning curve" trong môn (Model-assessment tr.38-39) là **sai số theo số mẫu huấn luyện**. Hình này là loss theo epoch | Gọi là "đường cong mất mát theo epoch" / "training curve" (Slide2 tr.16) |
| 2 | `BaoCao_BTL.md:30` | "Ngoài phạm vi: … deep learning" **mâu thuẫn** với §1.3, §4.1, §5.1 có LSTM/TCN | Xóa "deep learning" khỏi danh sách ngoài phạm vi |
| 3 | `BaoCao_BTL.md:181, 185` ("Kiểm định ML / DL") và cách dùng chung | Trong slide của môn, "tập kiểm định" (Slide6) / "thẩm định" (Slide3) / "xác thực" (Model-assessment) đều chỉ **validation**. Báo cáo dùng "kiểm định" cho kiểm định giả thuyết (DM, bootstrap). Hội đồng dễ hiểu nhầm | Thống nhất: train = huấn luyện, validation = **xác thực**, test/backtest = **kiểm tra**; "kiểm định thống kê" chỉ dùng cho DM / bootstrap. Thêm hộp thuật ngữ (snippet S8) |
| 4 | `BaoCao_BTL.md:82` "test_backtest … backtest" | "Backtest" không phải thuật ngữ của môn | Viết "tập kiểm tra (test), đánh giá theo kiểu rolling-origin (backtest)" |
| 5 | `BaoCao_BTL.md:53, 121`; `models.py:136` | Gọi "split-conformal", nhưng (i) không dùng hiệu chỉnh hữu hạn ⌈(n+1)q⌉/n, (ii) dữ liệu chuỗi thời gian không trao đổi được (exchangeable) nên bảo đảm coverage của conformal không còn | Viết "phân vị thực nghiệm của residual ngoài mẫu (kiểu split-conformal)", kèm một câu về giả định trao đổi được bị vi phạm. Coverage 0.88 so với 0.90 là bằng chứng thực nghiệm |
| 6 | `BaoCao_BTL.md:194-195` "Coverage … gần mức danh nghĩa" | Đúng, nhưng môn gọi là **hiệu chỉnh (calibration)** | Thêm "(độ hiệu chỉnh của dự báo phân vị)" |
| 7 | `BaoCao_BTL.md:172-173` "Ridge — ML tuyến tính" | Chưa sai, nhưng nên dùng tên của môn | "Hồi quy tuyến tính điều chuẩn L2 (Ridge)" |
| 8 | `models.py:76, 91` — `cluster` dạng số trong RF / XGB | Biến định danh mã hóa thứ tự (Slide6 tr.23) | One-hot hoặc categorical; ghi một câu trong báo cáo |
| 9 | `BaoCao_BTL.md:52` "Direct huấn luyện model cho từng horizon, hoặc một model chung có feature horizon" | Đúng; nhưng nên nói đây là **hồi quy đa đầu ra** (multi-output) được "trải phẳng" thành hồi quy đơn đầu ra với feature `horizon` | Thêm một câu |
| 10 | `BaoCao_BTL.md:118` "Loss L1 có mask (xấp xỉ WAPE)" | Chính xác hơn: tối thiểu L1 trên y/scale ước lượng **trung vị có điều kiện**; WAPE là L1 có trọng số theo tổng y | Bổ sung, đồng thời giải thích vì sao P50 của quantile XGB có WAPE tốt hơn XGB bình phương (đã có ý ở `M3:90`) |
| 11 | `M2:52` "Alpha … gần như không ảnh hưởng vì có khoảng 400k dòng train" | Đúng hướng, nhưng nên phát biểu theo bias–variance: n ≫ p nên phương sai của ŵ nhỏ, phạt L2 ít tác dụng | Snippet S7 |
| 12 | `M3:68` RF `max_samples 0.3` | Mỗi cây dùng mẫu bootstrap 30% (không phải N lần rút như Slide6 tr.48) | Ghi rõ "bootstrap con (subsampled bootstrap) 30% để giảm tương quan giữa cây và chi phí" |
| 13 | §5 nhiều chỗ, p-value DM cho ≥ 10 cặp | Không hiệu chỉnh đa so sánh | Nêu Holm hoặc ghi rõ là "khám phá" |

---

## 7. Danh sách ưu tiên

### P0 — bắt buộc trước khi nộp
1. **Thêm §2.0 "Định hình bài toán học máy"** ((T, E, P), loại nhiệm vụ, quy trình, huấn luyện / suy luận, rủi ro) và **§2.3 "Các mô hình học máy sử dụng"** (Ridge, CART, RF, Gradient Boosting / XGBoost, K-Means, + mô hình mới) kèm hàm mất mát và thuật toán tối ưu. Chỉ là viết, khoảng 0.5 ngày. Dùng snippet S1–S5.
2. **Bài toán phân lớp phụ (đề xuất A)** với Logistic Regression làm mô hình chính, GaussianNB, LinearSVC / SVC-RBF, cây / RF. Đánh giá: ma trận nhầm lẫn, P/R/F1, ROC-AUC, AP, log-loss, Brier, reliability; ngưỡng chọn trên validation; đánh giá một lần trên backtest.
3. **KNN regressor + cây quyết định đơn** vào bảng backtest (đề xuất B và D), kèm thí nghiệm chuẩn hóa / số chiều (KNN) và validation curve + cắt tỉa (cây).
4. **Chẩn đoán khái quát hóa** (đề xuất F): bảng train / val / test, validation curve, learning curve đúng nghĩa; đổi tên hình loss theo epoch.
5. **Sửa thuật ngữ / mâu thuẫn:** dòng 30 (DL ngoài phạm vi), hộp thuật ngữ xác thực / kiểm tra / kiểm định, vai trò backtest / holdout, khẳng định q và B cố định trước holdout (mục 6 #1–#4).

### P1 — nên có
6. SVR / LinearSVR trong backtest.
7. MLE Gaussian cho phân vị so với conformal + biểu đồ phần dư / QQ; đoạn Ridge = MAP.
8. CV forward-chaining có fold Giáng sinh 1996, báo mean ± SD (đề xuất G).
9. GD tự viết so với phương trình chuẩn so với sklearn (đề xuất E).
10. R², OLS / LASSO trong bảng tuning Ridge; one-hot `cluster`.
11. Elbow / silhouette cho k của K-Means.
12. CI bootstrap cho WAPE từng mô hình; đoạn hạn chế của bootstrap.

### P2 — nếu còn thời gian
13. GMM / EM với BIC so với K-Means; PCA 2D minh họa cụm.
14. Hiệu chỉnh Holm cho các kiểm định DM.
15. Đoạn giải thích vì sao không dùng OOB; công thức Var = ρσ² + (1−ρ)σ²/B cho ensemble.
16. Đặc trưng đa thức / tương tác cho Ridge.
17. Bảng tiêu chí ngoài độ chính xác (thời gian, bộ nhớ, diễn giải).

Gợi ý cập nhật `Slide_Outline.md`: thêm slide "2b. Bài toán học máy: (T, E, P) và quy trình" sau slide 2; slide "7b. Các mô hình của môn: Ridge → Cây → RF → XGB, KNN, SVR (cùng backtest)"; slide "9b. Phân lớp ngày đột biến: Logistic / NB / SVM — ROC, PR, ngưỡng theo chi phí"; slide "8b'. Bias–variance: validation curve và learning curve".

---

## 8. Đoạn văn mẫu để dán vào báo cáo

> Các số trong ngoặc `<…>` cần điền sau khi chạy. Văn bản viết theo giọng báo cáo hiện tại.

### S1 — §2.0 Định hình bài toán học máy (đặt đầu Chương 2)

> **2.0 Định hình bài toán học máy**
>
> Theo định nghĩa của Mitchell, một chương trình học từ kinh nghiệm E đối với nhiệm vụ T và thước đo P nếu hiệu năng trên T, đo bằng P, tăng lên nhờ E. Module dự báo của đề tài được phát biểu như sau:
>
> | Ký hiệu | Nội dung |
> |---|---|
> | **T** (nhiệm vụ) | Với mỗi ATM i và ngày gốc t₀, dự báo lượng tiền rút y_{i,t₀+h} cho h = 1..7 ngày tới. Đầu ra gồm dự báo điểm và các phân vị P50/P80/P90 |
> | **E** (kinh nghiệm) | Lịch sử rút tiền theo ngày của 111 ATM từ 1996-03-18 đến 1997-12-14 (train + validation). Dữ liệu được biến thành hơn 400 nghìn cặp (x, y) có nhãn bằng cửa sổ trượt (393 nghìn cặp trong riêng giai đoạn train): x gồm 38 đặc trưng chỉ dùng dữ liệu ≤ t₀ và lịch của ngày mục tiêu, y là lượng rút thực tế ngày t₀ + h |
> | **P** (thước đo) | Độ đo chính, cố định trước khi thực nghiệm: **WAPE** = Σ\|y − ŷ\| / Σy. Đây là MAE được chuẩn hóa theo tổng nhu cầu, nên so sánh được giữa các ATM có quy mô khác nhau và tỷ lệ với tổng tiền thiếu / thừa của mạng lưới. Độ đo phụ: MAE, RMSE, sMAPE, Bias; pinball loss và độ phủ (coverage) cho dự báo phân vị. Ở tầng quyết định: tổng chi phí vận hành và service level trong mô phỏng |
>
> Đây là bài toán **học có giám sát, dạng hồi quy** (đầu ra là đại lượng liên tục), cụ thể là hồi quy đa đầu ra (7 horizon) được trải phẳng thành một mô hình chung có đặc trưng `horizon`. Dự báo phân vị là **hồi quy phân vị**, tức ước lượng các phân vị của phân phối có điều kiện p(y | x). Bài toán phụ dự báo "ngày nhu cầu đột biến" (§5.x) là **phân lớp nhị phân có giám sát**.

### S2 — Bảng loại nhiệm vụ của từng thành phần

> | Thành phần | Loại | Mô hình / phương pháp | Ghi chú |
> |---|---|---|---|
> | Dự báo nhu cầu | Học có giám sát, hồi quy | Seasonal Naive, mean cùng thứ (mốc); Ridge, KNN, cây quyết định, Random Forest, XGBoost, SVR; LSTM, TCN; SARIMA, ETS | Cùng tập đặc trưng, cùng khung đánh giá |
> | Dự báo phân vị | Học có giám sát, hồi quy phân vị | XGBoost với pinball loss; phân vị residual ngoài mẫu; MLE Gaussian | Đánh giá bằng pinball và độ hiệu chỉnh (coverage) |
> | Cảnh báo ngày đột biến | Học có giám sát, phân lớp nhị phân | Hồi quy logistic, Gaussian Naive Bayes, SVM, cây / RF | Ngưỡng chọn theo chi phí trên tập xác thực |
> | Cụm hành vi ATM | Học không giám sát, phân cụm | K-Means trên profile thứ / ngày trong tháng / CV | Chỉ học trên train; dùng làm đặc trưng |
> | Phân bổ và lập lịch | **Không phải học máy**: tối ưu hóa (MILP) | PuLP + HiGHS, rolling horizon | Nhận đầu ra của mô hình dự báo |
> | Mô phỏng chính sách | Đánh giá quyết định | Mô phỏng tuần tự 70 ngày | Không phải học tăng cường: chính sách không học từ phần thưởng, mà giải lại bài toán tối ưu mỗi ngày dựa trên dự báo |

### S3 — Quy trình và tách huấn luyện / suy luận

> **Quy trình.** (1) Thu thập: NN5 bản có giá trị thiếu. (2) Chia dữ liệu theo thời gian: huấn luyện / xác thực / kiểm tra / holdout mô phỏng (§3.2). (3) Tiền xử lý: điền khuyết bằng median cùng thứ **trong quá khứ**, tạo đặc trưng trễ và lịch, chuẩn hóa theo trung bình 28 ngày trước t₀. (4) Huấn luyện trên tập huấn luyện, chọn siêu tham số trên tập xác thực. (5) Huấn luyện lại trên huấn luyện + xác thực với siêu tham số đã chốt, đánh giá một lần trên tập kiểm tra. (6) Triển khai: dự báo hằng ngày cho mô phỏng và dashboard.
>
> **Huấn luyện và suy luận.** Mọi phép biến đổi có tham số chỉ được học ở giai đoạn huấn luyện và được dùng lại nguyên vẹn khi suy luận: `StandardScaler` của Ridge nằm trong pipeline và chỉ fit trên dữ liệu huấn luyện; tâm cụm K-Means học trên giai đoạn train; danh sách ATM của mạng lưới chọn bằng CV tính trên train. Riêng hệ số chuẩn hóa `scale` không phải tham số học: nó được tính lại tại mỗi ngày gốc từ 28 ngày trước đó, nên khi suy luận chỉ cần dữ liệu đến t₀. Các unit test (`tests/test_leakage.py`, `test_imputation.py`, `test_deep.py`) xác nhận rằng thay đổi dữ liệu sau t₀ không làm thay đổi bất kỳ đầu vào nào của mô hình.

### S4 — Vai trò các tập dữ liệu (thay bảng §3.2)

> | Tập | Khoảng | Vai trò cho phép | Không được làm | Rủi ro / ghi chú |
> |---|---|---|---|---|
> | Huấn luyện | 1996-03-18 → 1997-10-19 | Học tham số, phép biến đổi, cụm | — | Chỉ có **một** mùa Giáng sinh (1996) |
> | Xác thực | → 1997-12-14 | Chọn siêu tham số, số cây (early stopping), số epoch, ngưỡng phân lớp; hiệu chỉnh phân vị residual | Báo cáo như kết quả cuối | Không có Giáng sinh, nên điểm xác thực lạc quan hơn tập kiểm tra (dịch chuyển phân phối) |
> | Kiểm tra (backtest) | → 1998-03-08, 12 ngày gốc | Đánh giá **một lần** Module dự báo với mô hình đã chốt; so sánh mô hình và kiểm định thống kê | Tinh chỉnh tiếp Module dự báo | Đồng thời là tập **hiệu chỉnh** (residual ngoài mẫu) cho Module tối ưu, và là cơ sở chọn XGBoost làm nguồn dự báo cho P4 |
> | Holdout mô phỏng | 1998-03-09 → 05-17 | Đánh giá **độc lập** toàn hệ thống (dự báo + tối ưu) | Chọn q, ngân sách hay mô hình | q = 0.9 và B = 1.25 × nhu cầu TB được cố định trước; đường trade-off theo q chỉ để mô tả |

### S5 — §2.3 Các mô hình học máy sử dụng (khung, mỗi mục 4–6 câu)

> **Hồi quy tuyến tính và Ridge.** Mô hình ŷ = wᵀx + b, học bằng cực tiểu tổng bình phương phần dư (hàm lồi). Ridge thêm phạt λ‖w‖², có nghiệm đóng ŵ = (XᵀX + λI)⁻¹Xᵀy và co hệ số về 0 để giảm phương sai. Dưới góc nhìn xác suất, nếu y | x ~ N(wᵀx, σ²) thì cực tiểu bình phương là **MLE**, còn Ridge là ước lượng **MAP** khi đặt tiên nghiệm w ~ N(0, (σ²/λ)·I). Đặc trưng được chuẩn hóa z-score trong pipeline vì phạt L2 phụ thuộc thang đo. Thứ trong tuần, horizon và khúc ngày trong tháng được mã hóa one-hot để mô hình tuyến tính biểu diễn được hiệu ứng mùa vụ.
>
> **Cây quyết định hồi quy (CART).** Chia không gian đặc trưng bằng các phép chia nhị phân x_j ≤ t. Tại mỗi nút chọn phép chia làm giảm SSE nhiều nhất; mỗi lá dự báo trung bình y của các mẫu trong lá. Độ sâu và số mẫu tối thiểu ở lá kiểm soát độ phức tạp: cây sâu có bias thấp, phương sai cao.
>
> **Random Forest.** Bagging nhiều cây sâu, mỗi cây học trên một mẫu bootstrap (ở đây là mẫu con 30% để giảm chi phí) và tại mỗi nút chỉ xét ngẫu nhiên 33% đặc trưng. Lấy trung bình B cây làm phương sai giảm còn ρσ² + (1 − ρ)σ²/B, nên việc chọn đặc trưng ngẫu nhiên (giảm ρ) quan trọng hơn việc thêm cây.
>
> **Gradient Boosting / XGBoost.** Cộng dần các cây nông: F_m = F_{m−1} + η·h_m, mỗi cây h_m khớp gradient âm của hàm mất mát tại dự báo hiện tại. Với mất mát bình phương, gradient âm chính là phần dư. Với **pinball loss** (hồi quy phân vị), mục tiêu hiệu chỉnh đổi theo, nhưng quy trình cộng cây giữ nguyên. Số cây được chọn bằng early stopping trên tập xác thực; max_depth, min_child_weight, subsample, colsample điều chuẩn độ phức tạp.
>
> **K-Means.** Phân cụm không giám sát, cực tiểu tổng bình phương khoảng cách Euclid tới tâm cụm, lặp hai bước gán / cập nhật. Đặc trưng profile được chuẩn hóa trước vì khoảng cách nhạy với thang đo; số cụm k chọn bằng elbow / silhouette (§3.4).
>
> *(Thêm tương tự cho KNN, SVR / SVM, hồi quy logistic, Gaussian Naive Bayes sau khi bổ sung.)*
>
> **Bảng mô hình → hàm mất mát → thuật toán tối ưu.**
>
> | Mô hình | Hàm mất mát | Tối ưu hóa |
> |---|---|---|
> | Ridge | Σ(y − ŷ)² + λ‖w‖² | Nghiệm đóng (hoặc gradient descent, §E) |
> | Cây / RF | SSE tại nút | Tham lam, chia nhị phân |
> | XGBoost (điểm / phân vị) | Bình phương / pinball | Boosting bậc hai (gradient + Hessian) |
> | LSTM / TCN | L1 có mask trên y/scale | AdamW mini-batch, early stopping |
> | Hồi quy logistic | Log-loss + L2 | lbfgs (gradient) |
> | SVM / SVR | Hinge / ε-insensitive + ½‖w‖² | Đối ngẫu (SMO) / liblinear |
> | K-Means | Tổng bình phương khoảng cách tới tâm | Lặp Lloyd |
>
> **Ba nguồn bất định** (theo bài Mô hình xác suất): bất định trong **dữ liệu** (nhiễu nhu cầu) được biểu diễn bằng dự báo phân vị; bất định **tham số** được giảm bằng nhiều dữ liệu (n ≫ p) và ensemble 3 seed cho DL; bất định **mô hình** được kiểm tra bằng cách so sánh nhiều họ mô hình trên cùng khung đánh giá.

### S6 — Vì sao không dùng K-fold / LOOCV / OOB ngẫu nhiên

> Dữ liệu là chuỗi thời gian và các mẫu (ATM, ngày gốc, horizon) chồng lấn mạnh: hai ngày gốc liền nhau chia chung 27/28 ngày trong cửa sổ đặc trưng. K-fold hoặc LOOCV xáo trộn ngẫu nhiên sẽ đặt các mẫu gần như trùng nhau vào cả fold huấn luyện lẫn fold xác thực, và dùng tương lai để dự báo quá khứ. Hệ quả là sai số xác thực lạc quan, đúng loại "mẫu gần trùng" mà bài Đánh giá mô hình cảnh báo. Vì cùng lý do, **lỗi OOB của Random Forest không phải ước lượng khái quát hóa hợp lệ** ở đây, và nhóm không dùng nó. Thay vào đó, nhóm tuân thủ nguyên tắc "quá khứ để học, tương lai để xác thực": chọn siêu tham số trên tập xác thực nằm sau tập huấn luyện (hoặc CV forward-chaining, §G), và đánh giá bằng rolling-origin trên tập kiểm tra nằm sau nữa.
>
> **Dịch chuyển phân phối.** Tập xác thực (10–12/1997) không có Giáng sinh, trong khi tập kiểm tra có. Vì vậy WAPE xác thực (≈15%) thấp hơn nhiều so với kiểm tra (≈18%), và early stopping chọn số cây theo một giai đoạn "dễ". Nhóm báo cáo riêng kết quả có và không có Giáng sinh để tách ảnh hưởng này.

### S7 — Diễn giải kết quả theo bias–variance

> - **Ridge** có sai số huấn luyện và xác thực đều cao và gần nhau (`<số>`), là dấu hiệu **bias cao**: mô hình tuyến tính không biểu diễn được tương tác phi tuyến giữa mùa Giáng sinh và mức nền. Điều chuẩn L2 gần như không tác dụng (WAPE xác thực 15.30% với α = 1 và 15.52% với α = 10⁵) vì n ≈ 393k ≫ p ≈ 55: phương sai của ŵ vốn đã nhỏ.
> - **Mô hình cây** (RF, XGBoost) giảm bias nhờ chia theo `days_to/since_christmas`, nên WAPE giảm khoảng 6 điểm so với Ridge, chủ yếu ở mùa lễ.
> - **Cây đơn** sâu có sai số huấn luyện thấp nhưng sai số xác thực cao (phương sai cao); Random Forest lấy trung bình nhiều cây ít tương quan nên giữ bias thấp mà giảm phương sai.
> - **Ensemble XGB + LSTM** không cải thiện vì sai số của hai mô hình tương quan cao (cùng sai ở Giáng sinh) và LSTM yếu hơn rõ rệt: theo ρσ² + (1 − ρ)σ²/B, khi ρ lớn thì lấy trung bình giảm phương sai rất ít.
> - **DL ở Giáng sinh:** với một mùa lễ duy nhất trong train, mạng có phương sai cao ở vùng ngoại suy; learning curve (§F) cho thấy `<khoảng cách train–val có / không thu hẹp khi tăng dữ liệu>`.

### S8 — Hộp thuật ngữ (đặt cuối Chương 1 hoặc Phụ lục)

> | Trong báo cáo | Thuật ngữ của môn | Tiếng Anh |
> |---|---|---|
> | Tập huấn luyện | Huấn luyện | train |
> | Tập xác thực (tuning) | Xác thực / thẩm định | validation |
> | Backtest | Tập kiểm tra, đánh giá rolling-origin | test (rolling-origin evaluation) |
> | Holdout mô phỏng | Tập kiểm tra độc lập của hệ thống | final hold-out |
> | Kiểm định | **Chỉ** dùng cho kiểm định thống kê (bootstrap, Diebold–Mariano) | hypothesis test |
> | Coverage | Độ hiệu chỉnh của dự báo phân vị | calibration |
> | Đường cong mất mát theo epoch | Training / loss curve | training curve |
> | Learning curve | Sai số theo cỡ tập huấn luyện | learning curve |
> | Residual ngoài mẫu | Dự đoán ngoài phần học (OOF / out-of-sample) | out-of-sample residual |

### S9 — Khung mục kết quả phân lớp (§5.x mới)

> **5.x Bài toán phụ: cảnh báo ngày nhu cầu đột biến**
>
> Nhãn y = 1 khi nhu cầu ngày mục tiêu vượt 1.3 lần trung bình 8 tuần cùng thứ (chỉ dùng dữ liệu ≤ t₀). Tỷ lệ lớp dương: 9.8% (huấn luyện), 11.3% (xác thực), 14.6% (kiểm tra, có Giáng sinh). Siêu tham số (C, γ, k) chọn theo AP trên tập xác thực; ngưỡng τ chọn trên tập xác thực bằng cực tiểu chi phí FP + `<c>`·FN; mô hình và τ được giữ cố định khi đánh giá trên tập kiểm tra.
>
> | Mô hình | ROC-AUC | AP | Log-loss | Brier | Precision | Recall | F1 (tại τ) |
> |---|---|---|---|---|---|---|---|
> | Luôn dự đoán 0 | 0.5 | `<tỷ lệ dương>` | … | … | – | 0 | 0 |
> | Hồi quy logistic | … | … | … | … | … | … | … |
> | Gaussian Naive Bayes | … | … | … | … | … | … | … |
> | Linear SVM (đã hiệu chỉnh) | … | … | … | … | … | … | … |
> | Random Forest / XGBoost | … | … | … | … | … | … | … |
>
> *Hình: ma trận nhầm lẫn tại τ, đường ROC và PR, biểu đồ độ tin cậy (reliability).* Diễn giải: `<so sánh AUC với AP vì lớp dương hiếm; NB hiệu chỉnh kém do giả định độc lập có điều kiện; hệ số logistic lớn nhất (odds ratio trên 1 SD) là …>`.

### S10 — Sửa dòng 30

> Ngoài phạm vi: tối ưu lộ trình xe (VRP), cơ cấu mệnh giá, tiền gửi / nạp ngược.

---

*Ghi chú phương pháp:* tỷ lệ lớp dương ở đề xuất A được tính bằng script tạm (không sửa dự án) trên `artifacts/nn5_clean.parquet` qua `stage_frames`, chỉ trên dòng `y_obs`. Ngưỡng 1.2 / 1.25 / 1.3 / 1.4 cho tỷ lệ dương trên train lần lượt là 17.1% / 12.8% / 9.8% / 6.2%.
