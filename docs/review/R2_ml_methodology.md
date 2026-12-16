# R2 — Review phương pháp ML (dự báo + đánh giá forecast→decision)

*Người review: vai "giám khảo ML khó tính". Chỉ đọc code/artifact, không sửa file nào của project. Mọi con số trong file này tự tính lại từ `artifacts/*.parquet` và `reports/tables/*.csv` (lần chạy Kaggle), trừ khi ghi rõ là trích từ docs. Script tạm nằm ngoài project.*

Thang mức độ:
- **Critical**: làm sai lệch một kết luận chính của báo cáo.
- **Major**: giám khảo chắc chắn hỏi tới; làm yếu kết luận hoặc thiếu phân tích chuẩn.
- **Minor**: nên sửa hoặc nên ghi chú trong phần "Threats to validity".

---

## 0. Đánh giá tổng quan

**Điểm mạnh (cần giữ, và nên nói rõ khi bảo vệ):**
- Vệ sinh leakage tốt hơn mức thường gặp ở BTL:
  - imputation chỉ dùng quá khứ (`nn5_loader.py:32-63`);
  - chỉ train và chấm điểm trên target quan sát thật (`backtest.py:84`, `metrics.py:24`);
  - cluster và network được chọn chỉ trên train (`clusters.py:11`, `prepare.py:55`);
  - có test perturbation tương lai (`tests/test_leakage.py:30`, `tests/test_deep.py:21`);
  - có assert trên mọi frame (`backtest.py:58-60, 74-75`).
- Quy trình 3 tầng train → validation → backtest → holdout tách bạch. Holdout của mô phỏng không được dùng để chọn mô hình dự báo nào.
- Có backtest với origin hằng ngày để gỡ nhiễu giữa horizon và thứ trong tuần. Có view bỏ Giáng sinh. Có paired bootstrap và DM với Newey–West.
- Conformal dùng residual out-of-sample. MILP lấy phân vị của nhu cầu **tích lũy** chứ không cộng các P90 theo ngày.

**Điểm yếu chính (tóm tắt):**
1. Thiết kế RQ3 gộp chung "độ chính xác điểm" với "mô hình bất định" và nhiễu của solver (G1–G3).
2. Một số câu giải thích trong M3b/BaoCao sai so với dữ liệu: lời giải thích cho h=7 mùa Giáng sinh; LSTM kém vì đâu; RQ1 dựa trên SHAP với feature trùng lặp (F1, F2, E1).
3. So sánh chưa cân: XGB dùng loss L2 còn DL dùng L1; SARIMA/ETS là "người rơm" (C1, C2).
4. Validation một cửa sổ và grid tune rất nhỏ (B1).
5. Kiểm định với 12 origin không có hiệu chỉnh đa so sánh (D1, D2).

---

## 1. Xử lý dữ liệu & leakage

### A1 — Lịch lễ có vẻ lệch 1 ngày so với timestamp NN5 — **Major**
**Bằng chứng.** Tỷ lệ tổng nhu cầu mạng so với mức TB tháng 11 ổn định (tự tính từ `nn5_clean.parquet`). Hai năm cho cùng một mẫu hình:

| Ngày (theo data) | 1996 | 1997 | Nếu dịch +1 ngày thì là |
|---|---|---|---|
| 12-23 | 1.68 | 1.92 | 24/12 (đỉnh rút tiền đêm Giáng sinh) |
| **12-24** | **0.25** | **0.27** | 25/12 (lễ, gần như không rút) |
| 12-25 | 0.33 | 0.39 | 26/12 Boxing Day |
| 12-30 | 1.05 | 1.37 | 31/12 |
| **12-31** | **0.37** | **0.41** | 1/1 (lễ) |
| 01-01 | 0.79 | 1.05 | 2/1 (ngày thường) |

- Profile tuần (`m1_day_of_week_profile.csv`): đỉnh thứ Năm 1.50, đáy thứ Bảy 0.71. Nếu dịch +1 ngày thì thành đỉnh thứ Sáu, đáy Chủ nhật. Với nước Anh thập niên 1990 thì cách đọc này hợp lý hơn.
- Các bank-holiday thứ Hai trong data lại cao hơn thứ Hai thường từ 1.29 đến 1.52 lần. Điều này khớp với "ngày thứ Ba sau kỳ nghỉ dài, rút bù".

Hệ quả:
- `is_holiday_gb`, `days_to/from_holiday` đang gắn vào sai ngày.
- Bảng M1 "ngày lễ 1.06×" và câu "bank holiday đơn lẻ có tác động nhỏ" có thể chỉ là artefact của việc lệch ngày.
- `days_to/since_christmas` không bị ảnh hưởng nhiều, vì mô hình học được ánh xạ nhất quán qua 2 năm. Nhưng nhóm SHAP "holidays/Christmas" và các diễn giải theo thứ trong tuần trong báo cáo cần xem lại.

**Sửa.** Thêm tùy chọn `calendar_shift_days` (0 / +1) trong `calendar_frame`, rồi so WAPE validation và backtest bỏ Giáng sinh của XGB. Nếu bản +1 tốt hơn thì ghi vào M1 như một phát hiện dữ liệu. Nếu không thì ghi rằng đã kiểm tra.
**Công sức:** khoảng 2–3 giờ, gồm 2 lần fit XGB.

### A2 — Những chỗ tập test/holdout đã "chạm" vào quyết định thiết kế — **Minor** (phải công khai)
Không có hyperparameter nào được tune trên backtest. Tuy vậy vẫn có các "researcher degrees of freedom" sau:
- (a) Conformal được chuyển sang calibration bằng origin hằng ngày **sau khi** nhìn thấy coverage theo h trên backtest (`docs/M3_models_quantile.md`, mục Thiết lập). Cách sửa có cơ sở, nhưng nó vẫn được kích hoạt bởi tập test.
- (b) `BEST` dùng cho kiểm định được chọn trên backtest (`build_notebooks.py:489-490`).
- (c) `budget_ratio: 1.25` được chọn sau smoke test trên **holdout** vì "ở 1.0 các policy không phân biệt được" (`config/simulation.yaml`, phần optimization). `time_limit_sec` cũng được benchmark trên cùng các instance đó.
- (d) Không có nhật ký các biến thể DL đã thử, ví dụ head có nền mùa vụ hay không, và cặp ensemble XGB+LSTM.

**Sửa.** Thêm mục "Threats to validity / decision log" vào BaoCao, liệt kê (a)–(d). Với (c), báo cáo thêm kết quả ở ratio 1.0. Bảng `m4_budget_sweep` đã có một phần.
**Công sức:** khoảng 1 giờ.

### A3 — Tập calibration của conformal không độc lập và không khớp mô hình — **Minor**
- `xp_tr` dùng `n_estimators = best_iter + 1`, mà `best_iter` được chọn bằng early stopping trên **cùng** validation. Residual dùng để calibrate (`build_notebooks.py:413-416`) vì vậy hơi lạc quan.
- Bảng residual này lại được áp cho mô hình fit trên train+val (`fitted["xgboost"]`), tức là một mô hình khác.
- Tính trao đổi được (exchangeability) bị vi phạm: residual cùng ngày của 111 ATM tương quan với nhau, nên cỡ mẫu calibration hiệu dụng chỉ khoảng 56 ngày chứ không phải khoảng 43k dòng.
- Kết quả: coverage P90 trên backtest là 0.876 (< 0.9).

**Sửa.**
- Chia validation làm hai nửa: early stopping trên 4 tuần đầu, calibrate trên 4 tuần sau.
- Hoặc dùng cross-conformal / residual từ CV theo thời gian (xem B1).
- Báo cáo coverage theo thời gian (E2).

**Công sức:** khoảng 2 giờ.

### A4 — Zero/imputation trong mô phỏng — **Minor**
`actual_matrix` (`experiment.py:75`) dùng `y` **đã điền**: holdout có 0.7% ô điền và 419 số 0 trên toàn data được coi là missing. Như vậy mô phỏng chạy trên nhu cầu "giả" ở các ngày đó, trong khi metric dự báo lại bỏ những ngày này. Ảnh hưởng nhỏ, nhưng nên ghi chú hoặc kiểm tra độ nhạy khi giữ nguyên số 0.
**Công sức:** khoảng 30 phút.

---

## 2. Thiết kế validation & tuning

### B1 — Một cửa sổ validation 56 ngày (không có Giáng sinh) và grid quá nhỏ — **Major**
**Bằng chứng.**
- Validation là 1997-10-20 → 12-14. Đó là 8 origin tuần cho tuning, và không có Giáng sinh, trong khi Giáng sinh là nguồn sai số lớn nhất của backtest.
- XGB chỉ có **5 cấu hình** (`m3_xgb_tuning.csv`), RF có **2**, DL có **0** (kiến trúc và lr cố định), Ridge có 5 alpha nhưng gần như không đổi gì.
- WAPE validation của các cấu hình XGB là 14.90 / 15.03 / 15.13 / 15.35 / 15.74. `use_atm=True` được chọn nhờ chênh 0.13 điểm so với cấu hình không có atm. Mức chênh này nằm trong nhiễu của 8 origin: chênh XGB−RF trên 12 origin có CI ±0.5.
- Early stopping dừng ở khoảng 93 cây (lr 0.05). Nghĩa là số cây được chọn theo dữ liệu tháng 10–12, không đại diện cho giai đoạn backtest.

**Sửa (chuẩn mà giám khảo kỳ vọng).**
- Dùng **CV theo thời gian, cửa sổ mở rộng**, 4 fold × 8 tuần. Ví dụ các cửa sổ validation kết thúc ở 1997-04-27, 06-22, 08-17 và 10-19, cộng thêm validation hiện tại.
- Tune bằng random search hoặc Optuna khoảng 30–40 trial cho XGB (hoặc LightGBM), trên các tham số `max_depth, min_child_weight, subsample, colsample, reg_lambda, learning_rate, objective`. Báo cáo mean ± sd WAPE qua các fold.
- Số cây cuối cùng lấy trung vị của `best_iter` qua các fold.
- Một fold "Giáng sinh chưa thấy" (train 1996-03 → 1996-11, val 1996-12-01 → 1997-01-12) giúp biết mô hình xử lý mùa lễ chưa gặp ra sao. Fold này chỉ dùng để chẩn đoán.

**Chi phí trên Kaggle 4 CPU:** XGB mất khoảng 5–13 giây mỗi lần fit (`m3_xgb_tuning.csv`), nên 40 trial × 4 fold mất khoảng 20–35 phút. RF mất 256–350 giây mỗi lần fit, nên chỉ nên thử 4–6 cấu hình × 2 fold, hoặc thay RF bằng LightGBM chế độ `rf`.
**Công sức:** 0.5–1 ngày.

### B2 — Early stopping trên validation rồi báo WAPE chính validation đó — **Minor**
Con số 14.90 là **selection score** chứ không phải ước lượng khả năng tổng quát hóa. Ảnh hưởng tới backtest gần như bằng 0, vì refit trên train+val dùng số cây cố định (`XGB_NTREE = best_iter × 1.1`) và backtest hoàn toàn sạch. Chỉ cần đổi nhãn trong bảng. Nếu đã làm B1 thì vấn đề tự hết.
**Công sức:** khoảng 15 phút.

### B3 — Độ nhạy theo số cây — **Minor**
Nên vẽ WAPE backtest bỏ Giáng sinh theo `iteration_range` (50 → 1000 cây) cho mô hình đã fit. Biểu đồ này trả lời câu hỏi "early stopping trên một cửa sổ không có lễ có làm mô hình underfit không". Đây cũng là một hình bias–variance rẻ (E4).
**Công sức:** khoảng 30 phút.

---

## 3. Tính công bằng của so sánh

### C1 — Loss không khớp: XGB điểm dùng L2, DL dùng L1, metric là WAPE (L1) — **Major**
**Bằng chứng** (tự tính, cùng 12 origin, 111 ATM; `xgb_q50` = P50 của `xgb_quantile`, mô hình này đã có sẵn trong `forecasts.parquet`):

| Mô hình | WAPE all_111 | bỏ Giáng sinh | holdout mạng 20 | holdout 111 |
|---|---|---|---|---|
| **xgb_q50** (pinball 0.5 ≈ L1) | **17.41** | **14.65** | **16.44** | **15.17** |
| tcn (L1) | 17.46 | 14.91 | 16.93 | 15.66 |
| xgboost (L2) | 17.73 | 15.12 | 16.78 | 15.56 |
| random_forest | 17.86 | 14.81 | 16.71 | 15.92 |

- Bootstrap tcn − xgb_q50 = +0.06 [−0.85, +0.93]. DM p = 0.89.
- Câu "TCN có WAPE thấp nhất" trong `KetQua_Kaggle.md` và M3b chỉ là artefact của loss. Nếu so XGB với cùng loại loss thì XGB ≥ TCN ở mọi view.
- RQ3 cũng không có `xgb_q50`, dù đây là mô hình có WAPE holdout tốt nhất.

**Sửa.** Dùng `objective="reg:absoluteerror"` (hoặc `reg:pseudohubererror`) cho XGB điểm, hoặc lấy `xgb_q50` làm "XGBoost" chính, rồi chạy lại các bảng so sánh. Ghi rõ "mọi mô hình học được đều tối ưu loss L1 cho khớp với WAPE".
**Công sức:** khoảng 1 giờ, cộng thời gian chạy lại notebook 03/03b.

### C2 — SARIMA/ETS là "người rơm" — **Major**
- Chỉ chạy trên 20 ATM, order cố định (1,0,1)(0,1,1)₇ (`stats_models.py:10-11`), **không có biến ngoại sinh lịch**, trong khi mọi mô hình ML đều có `days_to/since_christmas`.
- Bỏ Giáng sinh ra thì SARIMA 17.41 ≈ Ridge 17.29 trên mạng 20. Ở các origin sau Giáng sinh (01-04 → 01-18), SARIMA đạt 18.35, tốt hơn LSTM (27.47) và Ridge (19.97).
- Vì vậy "ML > thống kê" chủ yếu có nghĩa là "có feature Giáng sinh > không có".

**Sửa.**
- Dùng `statsforecast` (AutoARIMA/AutoETS/MSTL), nhanh hơn statsmodels khoảng 10–50 lần, chạy trên **cả 111 ATM** với cả origin tuần và origin ngày.
- Thêm SARIMAX có exog: dummy cho các ngày quanh Giáng sinh và bucket ngày trong tháng.
- Với 111 × 12 × 2 lần fit, joblib 4 core mất vài phút.

**Công sức:** 2–4 giờ.

### C3 — Bất cân xứng về ngân sách tune và ensembling — **Minor**
- DL là ensemble 3 seed, trong khi XGB chỉ 1 seed dù có `subsample=0.8` nên vẫn mang tính ngẫu nhiên.
- DL hoàn toàn không tune. XGB có 5 cấu hình, RF có 2.
- Không có số nào về phương sai theo seed của từng mô hình: `m3b_dl_tuning.csv` chỉ có val L1 của từng seed.

**Sửa.** Báo cáo WAPE backtest của **từng seed DL** (min/max/sd) và XGB với 3 seed. Áp ngân sách tune tương đương theo số trial (xem B1, F5).
**Công sức:** 2–3 giờ.

### C4 — Chọn ensemble XGB+LSTM là tùy ý — **Minor**
`add_ensemble` cố định cặp XGB+LSTM (`nb03b_cells.py:102-109`), tức là ghép với mô hình DL **yếu hơn**. Kết luận "ensemble không giúp" vì vậy chưa thuyết phục.

**Sửa.** Thêm XGB+TCN và XGB+RF+TCN. Trọng số (0 → 1, bước 0.1) chọn trên validation, không chọn trên backtest.
**Công sức:** khoảng 30–60 phút.

---

## 4. Kiểm định thống kê

### D1 — Bootstrap trên 12 origin xem như i.i.d. — **Major**
`bootstrap_wape_diff` (`metrics.py:39-57`) có ba vấn đề:
- (i) Resample 12 origin như thể độc lập, trong khi 3 origin quanh Giáng sinh và 3 origin ngay sau đó phụ thuộc lẫn nhau.
- (ii) Percentile CI với n = 12 thường hẹp hơn thực tế.
- (iii) "p-value" `2·min(P(diff≥0), P(diff≤0))` được tính từ phân phối bootstrap tập trung quanh ước lượng điểm, không phải phân phối dưới H0. Đây chỉ là xấp xỉ bằng cách đảo ngược CI.

**Bằng chứng:** chênh WAPE theo từng origin, kèm **sign-flip randomization test chính xác** trên 12 origin (4 096 hoán vị), do mình tự tính:

| So sánh | Chênh lệch theo origin (12 tuần) | Số tuần A thắng | p sign-flip | p bootstrap (docs) |
|---|---|---|---|---|
| tcn − xgboost | −3.5, 0.5, 1.1, 1.8, 1.1, 2.2, 0.1, −1.0, −1.9, −0.2, −1.4, 0.3 | 5/12 | 0.87 | 0.70 |
| lstm − xgboost | −2.7, 6.6, 3.4, 12.1, 13.7, 11.8, 2.4, −0.2, −1.5, 0.1, −0.4, 0.8 | 4/12 | **0.046** | 0.014 |
| lstm − ridge | … | 9/12 | 0.42 | 0.26 |
| ridge − naive | … | 9/12 | 0.0098 | (M2: CI [−12.4, −2.2]) |
| xgboost − ridge | … | 12/12 | 0.0005 | – |

Các kết luận lớn (cây > Ridge > baseline) vẫn đứng vững. Kết luận "LSTM kém XGB có ý nghĩa" yếu đi nhiều, vì nó dựa vào 3 origin sau Giáng sinh (xem F2).

**Sửa.**
- Thêm sign-flip test hoặc Wilcoxon trên 12 origin. Mỗi test chỉ khoảng 10 dòng code.
- Dùng **moving-block bootstrap** (block = 7 ngày) trên 78 origin ngày.
- Báo cáo kiểm định cho cả view bỏ Giáng sinh.
- Ghi "p < 0.001" thay vì "0.000".

**Công sức:** khoảng 2 giờ.

### D2 — Không hiệu chỉnh đa so sánh — **Major**
Tổng số kiểm định là khoảng 60: M2 có 3 bootstrap, 3 DM tuần và 14 DM theo từng horizon; M3 có 4 + 10; M3b có 8 bootstrap và 16 DM. Không có Holm/Bonferroni, cũng không có Model Confidence Set.
- Với Holm trong họ 8 cặp của M3b, LSTM−XGB (p = 0.014–0.02) **không còn ý nghĩa** ở mức α = 0.05.
- Các so sánh với baseline (p ≤ 0.005) vẫn đứng vững.

**Sửa.**
- Áp Holm theo từng họ giả thuyết (mỗi notebook một họ). Đây là `statsmodels.stats.multitest.multipletests`, 1 dòng.
- Hoặc dùng MCS của Hansen et al. (2011), có sẵn trong `arch.bootstrap.MCS`, với loss theo ngày.
- Một lựa chọn khác là Friedman + Nemenyi với 111 ATM làm khối, kèm critical-difference diagram. Kiểu hình này giám khảo ML rất quen.

**Công sức:** 1–2 giờ.

### D3 — Chi tiết của Diebold–Mariano — **Minor**
- Cài đặt đúng: Newey–West với trọng số Bartlett, lag 6 = h−1. Loss differential trung bình theo ATM cho mỗi ngày mục tiêu. Với origin tuần, mỗi ngày mục tiêu xuất hiện đúng 1 lần, T = 84.
- Thiếu hiệu chỉnh mẫu nhỏ **Harvey–Leybourne–Newbold**. Với h = 7, T = 84, thống kê cần nhân với √((T+1−2h+h(h−1)/T)/T) ≈ 0.923.
- Chuỗi loss differential không dừng (non-stationary), bị chi phối bởi 12-24 và 12-25 (WAPE 200–500%). Cần báo cáo thêm DM cho view bỏ Giáng sinh.
- DM tính trên MAE trung bình theo ngày (không trọng số theo volume), còn bootstrap tính trên WAPE. Hai cách gần nhau, nhưng nên ghi chú.

**Công sức:** khoảng 1 giờ.

---

## 5. Các phân tích chuẩn còn thiếu

### E1 — Kết luận RQ1 dựa trên SHAP với feature **trùng lặp chính xác** — **Major**
Theo `features.py:84-87`:
- `sdw_1 = y[t0+h−7] = lag_o{7−h}` với mọi h = 1..7, vì `ORIGIN_LAGS` chứa 0..6;
- `sdw_2 = lag_o13` khi h = 1;
- `sdw_4 = lag_o27` khi h = 1.

Như vậy "lag gần" là bản sao của một phần "lag cùng thứ". SHAP chia công cho các feature trùng nhau một cách tùy ý, tùy cây chọn cột nào trước. Vì vậy các câu sau **không được dữ liệu ủng hộ**:
- "Lag gần gần như vô dụng (0.4%)";
- "chiến lược Direct không bị thiệt so với Recursive" (BaoCao dòng 208-210, M3 mục RQ1).

Mức 0.4% chỉ cho thấy cây chọn tách theo `sdw_*`, không nói gì về giá trị thông tin của lag gần.

**Sửa.** Làm **ablation theo nhóm bằng cách train lại**: bỏ lần lượt {lag_o*}, {sdw_*}, {rolling}, {Christmas features}, {holiday}, {atm_cat + cluster}, {day_of_month, month}. Báo cáo ΔWAPE trên validation/CV và trên backtest (toàn bộ, bỏ Giáng sinh, riêng cửa sổ Giáng sinh). Đây cũng chính là **ablation feature Giáng sinh** mà đề bài nêu.
**Chi phí:** khoảng 8 lần fit XGB × 15 giây. **Công sức:** 2–3 giờ.

### E2 — Thiếu learning curve, chẩn đoán residual, phân tích lỗi, calibration theo thời gian — **Major** (gộp)
Calibration theo thời gian, do mình tự tính (P90, backtest tuần, 111 ATM):

| origin | 12-14 | 12-21 | 12-28 | 01-04 | 01-11 | … | 02-22 | 03-01 |
|---|---|---|---|---|---|---|---|---|
| xgb_conformal | **0.72** | 0.83 | 0.88 | 0.91 | 0.93 | … | 0.85 | 0.945 |
| xgb_quantile | **0.67** | 0.78 | 0.80 | 0.75 | 0.84 | … | 0.78 | 0.91 |

Coverage theo điều kiện:
- Theo ATM: conformal dao động 0.72–0.96. Với xgb_quantile, **35% ATM có coverage P90 < 0.8**.
- Theo cluster: cluster 3 (6 ATM, gồm T101/T37) chỉ đạt 0.82.
- Holdout: conformal 0.819 / **0.919**, hơi bảo thủ đúng như M3 dự đoán; quantile 0.757 / 0.868.

Những gì cần thêm (rẻ):

| Phân tích | Cách làm | Công sức |
|---|---|---|
| Learning curve theo lượng dữ liệu | Train XGB trên 3/6/9/12/19 tháng cuối của train → WAPE validation/CV. Trả lời câu "thêm dữ liệu có giúp không" | 1 giờ |
| Chẩn đoán residual | ACF residual theo h, Ljung–Box, bias theo thứ/ngày trong tháng, residual so với scale (dị phương sai), PIT histogram cho quantile | 1–2 giờ |
| Phân tích lỗi theo ATM/cluster/tứ phân vị CV | Scatter WAPE theo CV của 111 ATM; bảng theo cluster; top-5 ATM tệ nhất kèm nguyên nhân | 1 giờ |
| Calibration theo thời gian và theo điều kiện | Bảng trên; reliability diagram; **Mondrian conformal** theo cluster hoặc weekday; hoặc adaptive conformal (ACI, Gibbs & Candès 2021) cho drift | 2 giờ |
| Độ nhạy hyperparameter | Có sẵn khi làm B1 (vẽ WAPE CV theo depth/min_child_weight) | 0 |

### E3 — Thiếu baseline LightGBM/MLP dạng bảng — **Minor**
- Một MLP global trên **đúng 38 feature dạng bảng** (sklearn `MLPRegressor` hoặc torch 2 lớp) tách được câu hỏi "giá trị của bộ mã hóa chuỗi (LSTM/TCN) so với DL thường".
- LightGBM với `objective="l1"` là bản kiểm tra chéo rẻ cho XGB.

**Công sức:** khoảng 2 giờ.

### E4 — Bias–variance — **Minor**
Chưa có thảo luận bias–variance. Có thể làm rẻ như sau:
- Đường WAPE theo số cây hoặc độ sâu (B3);
- Phương sai theo seed (C3);
- Train/val gap của DL (learning curve theo epoch đã có).

Ghép lại thành một mục ngắn.

---

## 6. Deep learning

### F1 — Lời giải thích "h=7 bùng nổ trong mùa Giáng sinh" không khớp dữ liệu — **Major**
Docs (`M3b_deep_learning.md` mục 4, `BaoCao_BTL.md:191`) giải thích rằng nền 4 tuần cùng thứ chứa đợt tăng trước lễ, nên mô hình dự báo quá cao sau lễ. Có ba lý do cho thấy lời giải thích này sai.

1. **Hiện tượng chỉ xuất hiện ở backtest origin ngày.** Ở backtest origin tuần, h=7 của DL **tốt hơn** XGB: LSTM 22.6, TCN 18.8, XGB 24.7. Các số 58.1/53.9 trong docs là của origin ngày, nhưng docs không ghi rõ điều đó.
2. **Nền mùa vụ chỉ phụ thuộc vào ngày mục tiêu, không phụ thuộc h.** Ta có `base[:, j] = mean(y[target − 7k]), k=1..4` (`deep.py:120`, đã kiểm tra căn chỉnh). Cùng một ngày mục tiêu thì nền giống hệt nhau cho mọi h, nên nó không thể giải thích một hiệu ứng chỉ có ở h=7.
3. **Thực chất là output h=7 bị lệch pha 1 ngày.** Tỷ lệ Σdự báo/Σthực tế theo ngày mục tiêu (origin ngày, 111 ATM):

| target | TCN h=1..6 | **TCN h=7** | LSTM h=7 | XGB h=7 |
|---|---|---|---|---|
| 12-23 (đỉnh) | 0.59–0.73 | **0.25** | 0.25 | 0.81 |
| 12-24 (đáy) | 2.65–3.72 | **5.68** | 6.37 | 3.37 |
| 12-25 | 1.92–2.68 | **5.13** | 5.45 | 3.28 |
| 12-30 (đỉnh) | 0.68–0.76 | **0.23** | 0.25 | 0.86 |
| 12-31 (đáy) | 1.43–1.66 | 1.96 | 1.85 | 1.63 |

Output h=7 đặt "đáy lễ" sớm hơn 1 ngày: dự báo thấp đúng vào đỉnh 12-23/12-30 và cao vọt vào đáy 12-24/12-25.

Giả thuyết hợp lý: head dùng **MLP với input lịch phẳng 7×15 = 105 chiều** (`deep.py:116-121`), mỗi output có bộ trọng số riêng, được học từ **đúng một** mùa Giáng sinh (1996, lệch thứ so với 1997). Output cuối vì thế overfit. Đây là một dạng lỗi do variance cao, không phải do nền mùa vụ.

**Sửa.**
- (a) Viết lại đoạn giải thích trong M3b/BaoCao (bắt buộc, 30 phút).
- (b) Thử decoder **dùng chung giữa các horizon**: MLP áp lên từng ngày mục tiêu với input [z, emb, lịch của ngày đó, embedding của h]. Kiểu này giống XGB "1 model + feature horizon" và có ít tham số hơn.
- (c) Kiểm tra từng seed riêng để xem lệch pha có nhất quán hay chỉ do một seed.

**Công sức:** (a) 30 phút; (b)+(c) 3–4 giờ, GPU khoảng 15 phút.

### F2 — LSTM kém chủ yếu vì **cửa sổ input sau Giáng sinh bị nhiễm**, không phải vì "mùa Giáng sinh" — **Major**
WAPE theo nhóm origin tuần, 111 ATM, do mình tự tính:

| Nhóm origin | LSTM | TCN | XGB | RF |
|---|---|---|---|---|
| 12-14 → 12-28 (target trong mùa lễ) | 26.8 | **24.0** | 25.1 | 26.6 |
| **01-04 → 01-18** (target sau lễ, lookback 56 ngày và scale 28 ngày chứa đỉnh lễ) | **27.5** | 16.7 | 15.0 | 14.7 |
| ≥ 02-01 (cửa sổ sạch) | 14.6 | **14.0** | 14.9 | 14.5 |

- Khi cửa sổ sạch, LSTM ngang XGB, còn TCN tốt nhất.
- Toàn bộ khoảng cách +3.4 điểm WAPE của LSTM đến từ 3 origin mà input chứa đỉnh lễ. Các target này lại **nằm ngoài** `christmas_window`, nên view "bỏ Giáng sinh" vẫn giữ chúng. Đó là lý do LSTM bỏ Giáng sinh vẫn 18.58.
- Nguyên nhân: `scale = mean 28 ngày` và lịch sử chuẩn hóa không robust trước một sự kiện cực đoan. LSTM ngoại suy cái "mức nền giả" này.

**Sửa.**
- Scale robust: median 28 ngày, hoặc mean bỏ các ngày lễ.
- Winsorize `y_norm` (ví dụ clip ở 3).
- Thêm kênh cờ lễ/Giáng sinh vào **lịch sử** (hiện chỉ có ở tương lai).
- Thêm view "origin sạch" (≥ 1998-02-01) vào bảng kết quả.
- Sửa kết luận M3b: "TCN ổn định hơn LSTM" thực chất là "TCN robust hơn trước input bất thường".

**Công sức:** 2–3 giờ.

### F3 — Refit DL không tái tạo lịch learning rate — **Major**
- `ReduceLROnPlateau` chỉ gọi `sched.step(vl)` khi có `val` (`deep.py:215`).
- Ở stage 1, best epoch 30–59 đạt được **sau** nhiều lần giảm LR một nửa (patience 3).
- Ở stage 2/3 (refit, `nb03b_cells.py:77-78, 162-163`), không có val. Mạng train với **lr = 1e-3 cố định** đúng số epoch đó, nên ra một mô hình khác với mô hình đã được validate: nhiễu hơn, chưa "hạ nhiệt".
- Điều này có thể góp phần vào variance của head (F1).

**Sửa.**
- Ghi lại LR theo epoch ở stage 1 rồi phát lại y nguyên khi refit;
- hoặc dùng lịch không phụ thuộc val (cosine / OneCycle theo số epoch);
- và đánh giá luôn mô hình stage 1 (chỉ train) trên backtest để đo tác động của refit.

**Công sức:** 1–2 giờ, GPU khoảng 15 phút.

### F4 — Head có nền mùa vụ: ý tưởng tốt nhưng chưa ablation — **Minor**
- Học phần dư trên một baseline mạnh là thực hành tốt: giống residual/"naive + correction", và gần với tinh thần N-BEATS.
- Nhưng nền được hard-code là mean của 4 tuần cùng thứ, không robust trước outlier (F2), và chưa có bằng chứng là nó giúp.

**Sửa.** Ablation 3 biến thể (không nền / nền median / nền có gate học được), chạy 1 seed mỗi biến thể.
**Công sức:** 1 giờ code, GPU khoảng 10 phút.

### F5 — DL không tune; khái quát hóa quá mức — **Minor**
- Không có tìm kiếm nào trên `lookback ∈ {28, 56, 112}`, `hidden ∈ {32, 64, 128}`, `dropout ∈ {0.1, 0.3}`, `lr ∈ {1e-3, 3e-4}`.
- Câu "TCN ổn định hơn RNN, khớp y văn" được rút ra từ **một cấu hình chưa tune cho mỗi kiến trúc**.

**Sửa.** Random search 8–12 cấu hình × 1 seed, mỗi cấu hình khoảng 30–60 giây trên GPU, tổng khoảng 10–15 phút. Sau đó ensemble 3 seed cho cấu hình tốt nhất.
**Công sức:** 2 giờ.

### F6 — Mô hình hiện đại "ngoài syllabus": ước lượng khả thi

| Mô hình | Thư viện | Khớp với khung hiện tại | Công sức | Chạy trên Kaggle | Đáng làm? |
|---|---|---|---|---|---|
| **Chronos-Bolt** (small/base), zero-shot | `chronos-forecasting` | Chỉ cần context ≤ t0 → 7 bước, cho ra quantile; batch 111 × 90 origin | **0.5 ngày** | GPU vài phút (cần bật internet hoặc gắn weight làm dataset) | **Có**. Benchmark "foundation model" rẻ nhất. Lưu ý: kiểm tra model card xem NN5 có nằm trong tập pretrain không (nguy cơ nhiễm). Mô hình đơn biến nên sẽ yếu ở Giáng sinh, và đó chính là một phát hiện đáng báo cáo |
| **N-HiTS / NBEATSx** | `neuralforecast` | Global, có `futr_exog` (lịch), `cross_validation(step_size=7, n_windows=12, refit=False)` | 0.5–1 ngày | GPU 5–15 phút | **Có**. SOTA chuẩn cho dữ liệu dạng NN5 |
| DeepAR | `neuralforecast` / GluonTS | Phân phối xác suất, so được với conformal | 0.5 ngày | GPU khoảng 10 phút | Tùy chọn, hợp với phần quantile |
| TimesFM 2.x | `timesfm` | Zero-shot | 0.5 ngày | Dễ vướng phiên bản và cài đặt | Chỉ khi Chronos chạy suôn |
| PatchTST | `neuralforecast` | Lookback 56 khá ngắn để chia patch | 0.5–1 ngày | OK | Thấp |
| TFT | `neuralforecast` / pytorch-forecasting | Nặng, nhiều tham số; dữ liệu nhỏ | ≥ 1 ngày | OK | Thấp. Lợi ích chủ yếu là diễn giải bằng attention |

Khuyến nghị: chỉ làm **Chronos-Bolt zero-shot + N-HiTS có exog lịch**, dùng đúng các split và origin hiện có, rồi đưa vào cùng bảng và cùng kiểm định.

---

## 7. RQ3 — giá trị của dự báo đối với quyết định

Nhận xét chung: thiết kế "giữ policy P4, chỉ thay nguồn dự báo" là cách đánh giá task-based hợp lệ và được dùng trong y văn (forecast value added). Common random numbers cũng được giữ: seed lấy mẫu kịch bản cố định (`experiment.py:117-127`). Vấn đề nằm ở các biến gây nhiễu.

### G1 — Nguồn dự báo bị trộn lẫn với mô hình bất định — **Critical** (đối với cách diễn giải RQ3)
- Mỗi nguồn dùng **residual block của chính nó** từ backtest Dec–Mar (`residual_blocks`, `demand_paths.py:17-25`; `nb04_cells.py:105-121`). Giai đoạn này **có Giáng sinh**, mà Giáng sinh lại là nơi DL hỏng nặng nhất (F1).
- Residual tương đối `y/ŷ − 1` với ngưỡng `min_pred = 1e-6`, gần như không lọc gì, sinh ra block cực đoan. Mình tự tính: `max r` của TCN = **4 720**, LSTM = 1 964, naive = 240, XGB = 5.2. sd theo ngày: TCN 20.3, LSTM 8.5, XGB 0.26.
- Phân vị 90% của hệ số nhu cầu tích lũy 7 ngày (cum7_q90):

| nguồn | WAPE holdout | cum7_q90 (mọi origin) | cum7_q90 (bỏ origin lễ) | chi phí P4 |
|---|---|---|---|---|
| xgboost | 16.78 | 1.122 | 1.116 | 1013.8 |
| tcn | 16.93 | **1.196** | 1.126 | 1036.9 |
| lstm | 17.73 | 1.250 | 1.173 | 1059.6 |
| dow_mean_8w | 17.99 | 1.250 | 1.173 | 1060.0 |
| ridge | 18.05 | 1.275 | 1.169 | 1110.2 |
| seasonal_naive | 24.09 | 1.573 | 1.414 | 1261.8 |

- **Spearman(chi phí, độ rộng dải q90) = 0.994**, cao hơn **Spearman(chi phí, WAPE holdout) = 0.929**. OLS `cost ~ WAPE + band` cho hệ số WAPE ≈ 9.8 và hệ số band ≈ 395 (n = 8, chỉ có tính minh họa).
- TCN có WAPE holdout gần bằng XGB (+0.15) nhưng chi phí cao hơn 2.3%. Phần chênh này đến từ dải bất định bị phình vì Giáng sinh trong backtest.

→ Câu "dự báo tốt hơn (WAPE thấp hơn) → chi phí thấp hơn" thực ra đang đo **toàn bộ pipeline (điểm + residual bootstrap)**, không đo riêng độ chính xác điểm.

**Sửa (thiết kế 2×2, rẻ).**
- Arm A, như hiện tại: điểm và residual của chính nguồn đó.
- Arm B: điểm của nguồn đó + **residual chung**, ví dụ block của XGB (hoặc của từng nguồn nhưng bỏ origin lễ). Arm này tách riêng tác động của độ chính xác điểm.
- Arm C: q = 0.5 tất định (`D_eff = point`).
- Thay residual tương đối bằng **residual cộng đã chuẩn hóa** `(y − ŷ)/scale` (giống `ConformalResiduals`), hoặc chặn `ŷ ≥ 0.2·scale` để không còn r cực đoan.

**Công sức:** 2–3 giờ code. Runtime 9 nguồn × 3 arm × 3 seed × khoảng 2 phút, chia 4 core thì khoảng 1–1.5 giờ.

### G2 — Nhiễu từ solver tương quan với nguồn dự báo — **Major**
Gap MILP trung bình và tỷ lệ chạm time limit (3 giây) trong RQ3, do mình tự tính từ `simulation_results_analysis.parquet`:

| nguồn | gap TB % | chạm time limit % | chi phí |
|---|---|---|---|
| xgboost | 1.27 | 17–23 | 1013.8 |
| ens_xgb_lstm | 1.55 | 20–33 | 1014.6 |
| random_forest | 1.57 | 24–33 | 1025.2 |
| tcn | 2.89 | 34–51 | 1036.9 |
| dow_mean_8w | 3.40 | 34–57 | 1060.0 |
| seasonal_naive | 3.95 | 79–86 | 1261.8 |
| lstm | 4.11 | 46–57 | 1059.6 |
| ridge | **6.83** | **67–79** | 1110.2 |

- Spearman(WAPE, gap) = **0.81**. Dự báo càng tệ, dải càng rộng, MILP càng khó giải, gap càng lớn, chi phí càng cao. Đây là một kênh **ngoài** chất lượng dự báo.
- Chênh lệch chi phí giữa 5 nguồn đầu (1–2.3%) cùng cỡ với gap.
- Thêm dấu hiệu: ở S4, P4 **thắng oracle** (gap −2.1%), còn Pstar chạm time limit 78% (S4) và 85% (S2). Như vậy "oracle" không phải là cận dưới thật.

**Sửa.**
- Với RQ3 (và cả Pstar), tăng `time_limit_sec` lên 10–20 giây, hoặc đặt `mip_gap = 0.5%`.
- Báo cáo gap theo từng nguồn.
- Kiểm tra độ nhạy: chỉ giữ các ngày đã giải tới gap < 1%.

**Runtime:** khoảng 70 lần giải × 27 run × tối đa 10 giây, chia 4 core thì ≤ 1.5 giờ.

### G3 — Số lần lặp quá ít, chỉ một đường nhu cầu — **Major**
- 3 seed chỉ thay **tham số vận hành mô phỏng** (K, I0, τ). Nhu cầu luôn là **một** đường duy nhất: 70 ngày × 20 ATM cố định. Vì vậy std chỉ phản ánh nhiễu do mạng lưới.
- Chênh lệch ghép cặp với xgboost theo seed: ens_xgb_lstm −6.7 / +25.7 / −16.5; tcn +31.1 / +29.9 / +8.2; RF +12.8 / +16.7 / +4.8. Thứ hạng của top-5 **chưa phân định được**.

**Sửa.**
- Lặp trên **K = 10 mạng 20 ATM ngẫu nhiên** chọn từ 111 ATM, phân tầng theo CV như M1. Dự báo holdout đã có sẵn cho cả 111 ATM, nên không cần train lại.
- Báo cáo chênh lệch ghép cặp so với XGB kèm CI qua các mạng, và Spearman/Kendall kèm bootstrap CI.
- Bỏ oracle khỏi tương quan: oracle là kế hoạch tất định, khác hẳn loại với các nguồn còn lại.

**Công sức:** 2 giờ code, runtime 1–2 giờ.

### G4 — Một q = 0.9 chung cho mọi nguồn — **Minor**
Nguồn nào được calibrate khác thì sẽ có q tối ưu khác. So sánh công bằng nhất là so **đường biên chi phí–service** (quét q cho từng nguồn) rồi so đường biên, hoặc so chi phí ở cùng một mức service.
**Công sức:** chỉ là runtime (9 nguồn × 6 mức q × 2 seed), làm nếu còn thời gian.

---

## 8. Danh sách hành động theo ưu tiên

**P0 — bắt buộc trước khi nộp/bảo vệ (≈ 1 ngày)**
1. **RQ3 2×2 + residual chung + residual cộng chuẩn hóa** (G1). Tăng time limit cho RQ3 (G2). Lặp trên 10 mạng ATM (G3). *≈ 0.5 ngày, gồm runtime Kaggle 2–3 giờ.*
2. **Sửa loss của XGB** (`reg:absoluteerror`) hoặc dùng `xgb_q50` làm mô hình XGB chính, rồi cập nhật câu "TCN tốt nhất" (C1). *1 giờ.*
3. **Viết lại phần phân tích DL** trong M3b/BaoCao: h=7 chỉ có ở origin ngày và là lệch pha 1 ngày (F1); LSTM kém do input sau lễ (F2). Thêm view "origin sạch". *1 giờ.*
4. **Ablation nhóm feature bằng train lại**, gồm feature Giáng sinh, thay cho kết luận chỉ dựa SHAP. Sửa câu "lag gần vô dụng / Direct ≥ Recursive" (E1). *2–3 giờ.*
5. **Kiểm định:** sign-flip/Wilcoxon trên 12 origin, block bootstrap trên origin ngày, Holm theo họ, DM bỏ Giáng sinh + HLN (D1–D3). *2–3 giờ.*

**P1 — nên làm (≈ 1 ngày)**

6. CV theo thời gian 4 fold + random search cho XGB/LightGBM (40 trial). Random search nhỏ cho DL (10 cấu hình). Báo cáo phương sai theo seed (B1, C3, F5). *0.5–1 ngày.*
7. DL: phát lại lịch LR khi refit (F3), scale robust + clip input (F2), decoder chung giữa các horizon (F1b), ablation nền mùa vụ (F4). *0.5 ngày.*
8. Kiểm tra lịch lệch +1 ngày (A1). *2–3 giờ.*
9. AutoETS/AutoARIMA (statsforecast) cho cả 111 ATM + SARIMAX có exog lịch (C2). *3 giờ.*
10. Calibration theo thời gian và theo cluster, PIT, Mondrian conformal; tách tập early stopping khỏi tập calibration (E2, A3). *2–3 giờ.*

**P2 — điểm cộng "ngoài syllabus"**

11. Chronos-Bolt zero-shot + N-HiTS/NBEATSx có exog, dùng cùng backtest và kiểm định (F6). *≈ 1 ngày.*
12. Learning curve theo lượng dữ liệu, chẩn đoán residual (ACF/Ljung–Box), phân tích lỗi theo cluster/CV, đường bias–variance theo số cây (E2, E4, B3). *3 giờ.*
13. Mục "Threats to validity & decision log" (A2), đường biên chi phí–service theo nguồn cho RQ3 (G4), ensemble XGB+TCN chọn trọng số trên validation (C4). *2 giờ + runtime.*
