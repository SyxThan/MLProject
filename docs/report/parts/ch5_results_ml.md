## Chương 5. Kết quả học máy

Số liệu trong chương này lấy từ notebook 03, 03b, 03c, 03d, riêng mục 5.9 lấy từ notebook 05 và các bảng bổ sung (5.5b, 5.8b, mục 5.10) lấy từ notebook 06. Bảng đầy đủ nằm ở `docs/KetQua_Kaggle.md`.

### 5.1 Tinh chỉnh siêu tham số và đường cong xác thực

**Bảng 5.1.** Siêu tham số được chọn bằng kiểm định chéo theo thời gian (4 fold)

| Mô hình | Lưới / không gian tìm kiếm | Giá trị chọn | WAPE CV (± độ lệch chuẩn giữa các fold) |
|---|---|---|---|
| XGBoost | Ngẫu nhiên 12 cấu hình | độ sâu 8, `min_child_weight` 100, subsample 0.85, colsample 0.6, tốc độ học 0.1, 400 cây, **không** dùng mã ATM | 18.81 ± 6.93 |
| Random Forest | `max_features` {0.33, 0.5} × `min_samples_leaf` {10, 30} | 0.33; 10 | 19.06 ± 6.99 |
| Ridge | $\alpha \in \{10^{-2}, 1, 10^2, 10^4\}$ | $10^4$ (đường cong gần như phẳng) | 19.37 ± 6.41 |
| KNN | $k \in \{5, 10, 20, 40, 80, 160\}$ | 40 | 19.89 ± 6.60 |
| Cây quyết định | độ sâu ∈ {3, 5, 8, 12, 16, 24} | 8 | 20.98 ± 7.06 |
| SVR | $C \in \{0.1, 0.3, 1, 3, 10\}$ | 0.1 | 21.49 ± 10.52 |

Độ lệch chuẩn giữa các fold lớn (khoảng 7 điểm) vì fold 1 chứa Giáng sinh 1996: WAPE ở fold này khoảng 31%, so với 13–16% ở các fold còn lại. Hiện tượng này lặp lại ở mọi mô hình.

![Hình 5.1](../../reports/figures/m3_validation_curves.png)
**Hình 5.1.** Đường cong xác thực. Xanh: WAPE trên tập huấn luyện; cam: WAPE CV, thanh lỗi là độ lệch chuẩn giữa 4 fold.

Hình 5.1 cho thấy đủ các dạng đánh đổi bias–variance (độ lệch – phương sai) trong bài giảng:
- **Cây quyết định:** khi tăng độ sâu từ 3 lên 24, WAPE huấn luyện giảm đều (18.1 → 12.2) trong khi WAPE CV đi theo hình chữ U (21.7 → 21.0 ở độ sâu 8 → 23.0).
  - Cây nông thì **chưa khớp** (bias cao).
  - Cây sâu thì **quá khớp** (variance cao).
- **KNN:** $k$ nhỏ cho phương sai cao (CV 21.1 ở $k = 5$). $k$ quá lớn làm mượt quá mức (20.0 ở $k = 160$). Tối ưu ở $k = 40$.
  - WAPE huấn luyện của KNN gần như bằng 0: từ $1.0\cdot10^{-6}$% ở $k=5$ đến $2.3\cdot10^{-5}$% ở $k=160$ (`m3_validation_curve_knn.csv`). Lý do: với trọng số nghịch đảo khoảng cách, mỗi điểm huấn luyện là láng giềng của chính nó với khoảng cách 0. Phần dư rất nhỏ còn lại có thể đến từ sai số làm tròn khi tính khoảng cách tới chính nó, hoặc từ vài điểm trùng đặc trưng khác nhãn. Vì vậy **sai số huấn luyện của KNN không mang thông tin**, và chỉ CV mới đánh giá được mô hình.
- **SVR:** $C$ càng lớn (phạt vi phạm biên $\varepsilon$ càng mạnh, tức điều chuẩn càng yếu) thì sai số huấn luyện càng giảm nhưng CV càng tăng (21.5 → 25.2). Giá trị tốt nhất nằm ở **biên** của lưới ($C = 0.1$), nên lẽ ra cần mở rộng lưới về phía $C$ nhỏ hơn. Đây là một hạn chế.
- **Ridge:** đường cong phẳng. Ma trận thiết kế có đa cộng tuyến chính xác (one-hot đủ mọi mức cùng hệ số chặn, và `is_weekend`), nên $X^\top X$ suy biến; nghiệm được tính bằng giả nghịch đảo (`lstsq`). Các giá trị $\alpha \le 10^4$ nhỏ so với các trị riêng lớn của $X^\top X$ (khoảng 400 nghìn dòng), nên phạt L2 gần như không thay đổi dự báo. Sai số huấn luyện (15.8) và CV (19.4) cùng cao: Ridge bị giới hạn bởi **bias** (mô hình tuyến tính) chứ không bởi phương sai.

### 5.2 Độ chính xác trên tập kiểm tra

**Bảng 5.2.** WAPE (%) trên tập kiểm tra, 12 ngày gốc theo tuần (`m3b_wape_summary.csv`)

| Mô hình | Nhóm | 111 ATM | Bỏ Giáng sinh | Ngày gốc sạch (≥ 1998-02-01) | Mạng lưới 20 ATM |
|---|---|---|---|---|---|
| Seasonal Naive | cơ sở | 30.68 | 22.11 | 20.43 | 29.42 |
| Trung bình 8 tuần cùng thứ | cơ sở | 29.01 | 21.74 | 19.35 | 28.73 |
| SARIMA / ETS | thống kê | – | – | – | 25.01 / 26.37 |
| Hồi quy tuyến tính OLS | môn học | 21.76 | 17.98 | 16.40 | 21.21 |
| Ridge | môn học | 21.83 | 18.01 | 16.44 | 21.27 |
| Cây quyết định | môn học | 19.75 | 17.20 | 16.22 | 18.95 |
| SVR (RBF) | môn học | 19.06 | 16.74 | 16.06 | 18.25 |
| KNN | môn học | 18.03 | 16.51 | 15.91 | 17.19 |
| Random Forest | môn học | 16.61 | 14.63 | 14.33 | 15.64 |
| **XGBoost** | boosting | **16.10** | **14.40** | 14.25 | **15.11** |
| LSTM | DL | 20.68 | 18.52 | 14.77 | 19.70 |
| TCN | DL | 18.01 | 15.20 | **14.02** | 17.30 |
| Tổ hợp XGB + LSTM | ML + DL | 17.29 | 15.61 | 14.18 | 16.37 |

**Thứ tự các mô hình của môn học** đúng như lý thuyết dự đoán:
1. Mô hình tuyến tính (OLS ≈ Ridge, 21.8%) thua các mô hình phi tuyến.
2. Mô hình phi tuyến đơn lẻ (cây 19.8%, SVR 19.1%, KNN 18.0%) đứng giữa.
3. Phương pháp tổ hợp (RF 16.6%, XGBoost 16.1%) tốt nhất.

So với mô hình cơ sở tốt nhất (trung bình cùng thứ, 29.01%), XGBoost giảm WAPE xuống 16.10%, tức 12.91 điểm phần trăm, hay 44.50% theo tỷ lệ. So với Seasonal Naive (30.68%), mức giảm tương đối là 47.52%. Xếp hạng giữ nguyên với RMSE và sMAPE (xem `m3_backtest_overall.csv`).

**Sai số gần như không tăng theo tầm dự báo.** WAPE của XGBoost là 15.9% ở $h = 1$ và 16.3% ở $h = 7$ (origin hằng ngày; Hình 5.2, trái). Điều này khớp với kết quả ablation ở mục 5.4: thông tin dự báo nằm ở chu kỳ tuần và lịch, không nằm ở vài ngày vừa qua.

![Hình 5.2](../../reports/figures/m3b_dl_vs_ml.png)
**Hình 5.2.** Trái: WAPE theo tầm dự báo (origin hằng ngày, 111 ATM). Phải: WAPE theo ngày gốc (mạng lưới 20 ATM); đỉnh ở ngày gốc 1997-12-22 là tuần Giáng sinh.

**Giáng sinh chiếm phần lớn sai số** (Hình 5.2, phải). Ở ngày gốc 1997-12-22, WAPE trên mạng lưới 20 ATM là:
- XGBoost 27.4%, Random Forest 28.5%;
- LSTM 41.1%, TCN 40.9%;
- Ridge 51.5%;
- Seasonal Naive 104.8%.

Hiệu ứng Giáng sinh là phi tuyến và có ngưỡng: tăng trước lễ, sụt trong lễ. Mô hình cây tách được trực tiếp theo `days_to/since_christmas`, còn mô hình tuyến tính thì không. Vì vậy khi bỏ mùa Giáng sinh, khoảng cách giữa Ridge và XGBoost thu hẹp từ 5.7 xuống 3.6 điểm.

### 5.3 Kiểm định thống kê

**Bảng 5.3.** XGBoost so với từng mô hình. ΔWAPE = XGBoost − mô hình B (âm nghĩa là XGBoost tốt hơn). Bootstrap B = 2000; Holm hiệu chỉnh trong họ 8 phép so sánh.

| Mô hình B | ΔWAPE | CI 95% | p Holm (bootstrap) | Số ngày gốc XGB tốt hơn | p Holm (sign-flip) | p Holm (DM) |
|---|---|---|---|---|---|---|
| Seasonal Naive | −14.58 | [−26.92; −5.99] | 0.008 | 12/12 | 0.004 | 0.020 |
| TB cùng thứ | −12.91 | [−21.45; −6.83] | 0.008 | 12/12 | 0.004 | 0.006 |
| OLS | −5.66 | [−9.11; −3.17] | 0.008 | 12/12 | 0.004 | 0.004 |
| Ridge | −5.73 | [−9.19; −3.21] | 0.008 | 12/12 | 0.004 | 0.004 |
| Cây quyết định | −3.65 | [−4.86; −2.38] | 0.008 | 11/12 | 0.004 | 0.001 |
| SVR | −2.96 | [−4.05; −2.08] | 0.008 | 12/12 | 0.004 | < 0.001 |
| KNN | −1.93 | [−2.62; −0.98] | 0.008 | 11/12 | 0.007 | 0.002 |
| Random Forest | −0.51 | [−0.91; −0.10] | 0.015 | 9/12 | 0.037 | 0.020 |

Ở đây p Holm (bootstrap) bằng 0.008 vì giá trị p nhỏ nhất có thể có là $2/(B+1) \approx 0.001$, nhân với hệ số Holm.

XGBoost tốt hơn mọi mô hình của học phần và các mô hình cơ sở **có ý nghĩa thống kê sau hiệu chỉnh đa so sánh**, theo cả ba loại kiểm định; khác biệt với TCN và tổ hợp XGBoost + LSTM không có ý nghĩa. Khoảng tin cậy bootstrap không được hiệu chỉnh đa so sánh. Trên mạng lưới 20 ATM, XGBoost cũng tốt hơn SARIMA và ETS (DM, p Holm = 0.041 cho cả hai).

So với Random Forest, khác biệt có ý nghĩa thống kê nhưng **rất nhỏ về thực tế**: 0.5 điểm WAPE, và XGBoost chỉ tốt hơn ở 9/12 ngày gốc. Mục 6.4 sẽ cho thấy khác biệt này không còn phân biệt được ở tầng ra quyết định.

### 5.4 Chẩn đoán quá khớp và yếu tố quyết định (RQ1)

**Bảng 5.4.** WAPE (%) trên tập huấn luyện, CV và tập kiểm tra (`m3_fit_diagnosis.csv`)

| Mô hình | Huấn luyện | CV | Kiểm tra | Kiểm tra − huấn luyện |
|---|---|---|---|---|
| XGBoost | 11.96 | 18.81 | 16.10 | 4.14 |
| Random Forest | 10.38 | 19.06 | 16.61 | 6.23 |
| KNN | 0.00 | 19.89 | 18.03 | 18.03 |
| SVR | 14.15 | 21.49 | 19.06 | 4.91 |
| Cây quyết định | 16.07 | 20.98 | 19.75 | 3.68 |
| OLS / Ridge | 16.19 / 16.18 | – / 19.37 | 21.76 / 21.83 | 5.6 |

- WAPE kiểm tra thấp hơn WAPE CV vì CV bị kéo lên bởi fold Giáng sinh 1996, nơi mô hình chưa từng thấy Giáng sinh nào.
- Random Forest có khoảng cách huấn luyện–kiểm tra lớn nhất trong các mô hình tổ hợp (6.2 điểm). Đây là dấu hiệu quá khớp nhẹ, dù RF đã có lá tối thiểu 10 mẫu.
- XGBoost cân bằng hơn: dùng hàm mất mát L1, cột con 0.6 và `min_child_weight` 100.

![Hình 5.3](../../reports/figures/m3c_learning_curves.png)
**Hình 5.3.** Đường cong học: WAPE huấn luyện và xác thực theo cỡ tập huấn luyện (5% → 100%).

**Đường cong học** (Hình 5.3):
- **Ridge:** WAPE huấn luyện và xác thực sát nhau ở mọi cỡ dữ liệu (khoảng 16%). Đây là dạng **bias cao** điển hình: thêm dữ liệu không giúp được, cần mô hình phức tạp hơn.
- **XGBoost:** WAPE xác thực gần như phẳng (15.0 → 15.2) ngay từ 5% dữ liệu. Mô hình đã bão hòa với lượng thông tin hiện có. Phần sai số còn lại chủ yếu là nhiễu không giảm được và sự kiện hiếm.
- **Cây quyết định và Random Forest:** WAPE huấn luyện giảm khi thêm dữ liệu, còn WAPE xác thực gần như đứng yên. Khoảng cách giữa hai đường là 2.8 điểm với cây và 5.1 điểm với RF; đó là phần **variance**. RF có WAPE xác thực thấp hơn cây khoảng 2 điểm (15.4 so với 17.4) nhờ lấy trung bình nhiều cây ít tương quan với nhau, đúng cơ chế giảm phương sai của bagging.

**Ablation nhóm đặc trưng** (Bảng 5.5): bỏ từng nhóm đặc trưng, huấn luyện lại XGBoost, rồi đo lại WAPE bằng CV.

**Bảng 5.5.** Ablation nhóm đặc trưng và tỷ trọng SHAP

| Nhóm bị bỏ | ΔWAPE CV khi bỏ | Tỷ trọng mean\|SHAP\| |
|---|---|---|
| Lịch tháng | +0.34 | 8.5% |
| Độ trễ cùng thứ | +0.24 | 51.5% |
| Toàn bộ lễ (gồm Giáng sinh) | +0.24 | 19.6% |
| Thống kê cửa sổ trượt | +0.05 | 7.6% |
| Riêng Giáng sinh | +0.03 | (nằm trong nhóm lễ) |
| Độ trễ gần ngày gốc | +0.02 | 2.2% |
| Mã ATM | **−0.26** (bỏ đi thì tốt hơn) | – |

Hai cách đo trả lời hai câu hỏi khác nhau:
- **SHAP** đo mô hình *đang dựa vào* đặc trưng nào. Theo SHAP, độ trễ cùng thứ chiếm hơn một nửa tỷ trọng.
- **Ablation** đo đặc trưng nào *không thể thay thế*. Khi bỏ độ trễ cùng thứ, WAPE chỉ tăng 0.24 điểm, vì thống kê cửa sổ trượt và thứ trong tuần mang thông tin gần tương tự. Các đặc trưng tương quan mạnh "chia nhau" công lao.

**Kết luận cho RQ1:**
- Nhu cầu được quyết định chủ yếu bởi **chu kỳ tuần, chu kỳ tháng (ngày lương) và lịch lễ**.
- Vài ngày gần nhất gần như không thêm thông tin (+0.02 điểm khi bỏ). Đây là căn cứ cho chiến lược Direct.
- Mã ATM làm mô hình **quá khớp** (bỏ đi giảm WAPE 0.26 điểm). Kết quả này nhất quán với việc bước tìm kiếm ngẫu nhiên đã chọn cấu hình không dùng mã ATM.

Lưu ý: các ΔWAPE trong ablation đều nhỏ so với độ lệch chuẩn giữa các fold, nên chỉ nên đọc là xu hướng.

### 5.5 Gradient descent và phân cụm

**Gradient descent tự cài so với nghiệm đóng** (hồi quy tuyến tính, đặc trưng đã chuẩn hóa; Hình 5.4):

| Bộ giải | WAPE xác thực | Chênh lệch hệ số lớn nhất so với nghiệm đóng |
|---|---|---|
| Nghiệm đóng $\theta = (X^\top X)^{-1}X^\top y$ | 15.80 | 0 |
| GD, tốc độ học 0.003 | 20.62 | 0.168 (chưa hội tụ) |
| GD, tốc độ học 0.03 | 15.80 | 0.0025 (hội tụ) |
| GD, tốc độ học 0.3 | $3.6 \times 10^{89}$ | phân kỳ |

Ba trường hợp minh họa đúng lý thuyết ở Slide 2:
- Tốc độ học quá nhỏ thì hội tụ chậm.
- Tốc độ học vừa phải thì hội tụ. Vì $X^\top X$ suy biến, GD xuất phát từ 0 hội tụ về nghiệm chuẩn nhỏ nhất, chính là nghiệm `lstsq`.
- Tốc độ học vượt ngưỡng $2/\lambda_{\max}(X^\top X/n)$ thì phân kỳ.

![Hình 5.4](../../reports/figures/m3c_gradient_descent.png)
**Hình 5.4.** Hàm mất mát theo số vòng lặp của gradient descent với ba tốc độ học.

**K-Means.**
- Tiêu chí silhouette đạt cao nhất ở $k = 3$ (0.204). Ở $k = 4$, giá trị đã dùng trong pipeline, silhouette là 0.142. Đường elbow không có điểm gãy rõ.
- Lựa chọn $k = 4$ có trước khi phân tích silhouette, nên không phải giá trị tối ưu theo tiêu chí nào. Tổng tỷ trọng SHAP của 4 đặc trưng cụm chỉ khoảng 2.3%.
- Notebook 06 chạy lại kiểm định chéo 4 fold của XGBoost (máy cá nhân) với $k=3$, $k=4$ và không dùng cụm (Bảng 5.5b, `m6_kmeans_downstream.csv`). WAPE CV chênh nhau dưới 0.01 điểm, nên silhouette tốt hơn ở $k=3$ không chuyển thành dự báo tốt hơn, và giữ $k=4$ không làm đổi kết luận nào.

**Bảng 5.5b.** WAPE (%) của XGBoost theo số cụm K-Means (cột Kiểm tra chỉ để tham khảo).

| Phương án | WAPE CV | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Kiểm tra |
|---|---|---|---|---|---|---|
| $k=3$ | 18.78 | 30.81 | 15.89 | 13.31 | 15.10 | 16.23 |
| $k=4$ (đã dùng) | 18.77 | 30.61 | 15.91 | 13.26 | 15.30 | 16.22 |
| Không dùng cụm | 18.78 | 30.45 | 15.97 | 13.35 | 15.35 | 16.32 |
- Báo cáo ghi nhận đây là một điểm chưa tối ưu (xem nhật ký quyết định).

### 5.6 Mô hình học sâu (ngoài chương trình)

- **Huấn luyện.** Dừng sớm xảy ra ở epoch 30–39 với LSTM và 33–57 với TCN. L1 xác thực tốt nhất là 0.160 với LSTM và 0.151 với TCN. Hình `m3b_learning_curves.png` cho thấy L1 huấn luyện tiếp tục giảm trong khi L1 xác thực đi ngang: đó là thời điểm bắt đầu quá khớp.

**Bảng 5.6.** Kiểm định cho mô hình DL (Holm trong họ 8 phép so sánh)

| So sánh | ΔWAPE | CI 95% | p Holm (bootstrap) | p Holm (DM) | Kết luận |
|---|---|---|---|---|---|
| TCN − XGBoost | +1.91 | [+0.11; +4.24] | 0.064 | 0.164 | Không khác biệt có ý nghĩa |
| LSTM − XGBoost | +4.58 | [+1.67; +8.04] | 0.008 | 0.026 | LSTM kém hơn |
| TCN − Ridge | −3.82 | [−5.12; −2.65] | 0.008 | < 0.001 | TCN tốt hơn |
| LSTM − Ridge | −1.15 | [−3.69; +1.55] | 0.414 | 0.479 | Không khác biệt |
| LSTM − TCN | +2.67 | [+0.88; +4.87] | 0.008 | 0.067 | LSTM kém hơn (bootstrap) |
| Tổ hợp XGB+LSTM − XGBoost | +1.19 | [+0.15; +2.44] | 0.060 | 0.144 | Không cải thiện |

**Vì sao DL không vượt mô hình cây?** Phân tích theo ngày gốc (Hình 5.2, phải) chỉ ra nguyên nhân cụ thể:
1. **Tuần Giáng sinh.** Ở ngày gốc 1997-12-22, cả hai mạng đều sai khoảng 41%, so với 27% của XGBoost. Tập huấn luyện chỉ có một mùa Giáng sinh. Mạng neural khó ngoại suy từ một sự kiện duy nhất, trong khi cây có thể tách trực tiếp theo `days_to_christmas`.
2. **Ba tuần sau Giáng sinh** (ngày gốc 05/01 đến 19/01). LSTM vẫn sai 24–25%, trong khi XGBoost chỉ 11.5–14.2%. Lý do là cửa sổ đầu vào 56 ngày của LSTM vẫn chứa đoạn Giáng sinh bất thường, và LSTM đọc trực tiếp chuỗi thô nên bị "nhiễu" theo. XGBoost dùng các tổng hợp như trung bình 8 tuần cùng thứ cùng đặc trưng `days_since_christmas`, nên ít bị ảnh hưởng hơn. TCN hồi phục nhanh hơn LSTM.
3. **Khi bỏ các ngày gốc bị ảnh hưởng** (góc nhìn "ngày gốc sạch", từ 1998-02-01), thứ tự đảo lại: TCN 14.02%, tổ hợp 14.18%, XGBoost 14.25%, RF 14.33%, LSTM 14.77%.

**Kết luận:** góc nhìn "ngày gốc sạch" chỉ có 5 ngày gốc, được đặt ra sau khi xem kết quả và không có kiểm định, nên chỉ có thể nói TCN ngang XGBoost ở điều kiện bình thường. Nhưng với dữ liệu nhỏ (111 chuỗi × khoảng 2 năm) và sự kiện hiếm chỉ xuất hiện một lần, mô hình cây bền vững hơn. Kết quả này phù hợp với Vangala & Ravi [10].

### 5.7 Dự báo phân vị

**Bảng 5.7.** Độ phủ và mất mát phân vị chuẩn hóa (sPinball %) trên tập kiểm tra, 111 ATM

| Phương pháp | Độ phủ P50 | Độ phủ P80 | Độ phủ P90 | sPinball 0.8 | sPinball 0.9 |
|---|---|---|---|---|---|
| Lý tưởng | 0.50 | 0.80 | 0.90 | – | – |
| XGBoost phân vị | 0.501 | 0.751 | 0.846 | 6.23 | 4.42 |
| **Conformal** | 0.502 | 0.775 | 0.876 | **6.14** | **4.27** |
| Gaussian MLE | 0.462 | 0.854 | 0.925 | 6.29 | 4.34 |
| Conformal, bỏ Giáng sinh | 0.509 | 0.797 | 0.896 | 5.39 | 3.73 |

- **Conformal** cho mất mát phân vị thấp nhất và độ phủ gần mức danh nghĩa nhất. Khi bỏ Giáng sinh, độ phủ gần như đúng (0.797 / 0.896). Sai lệch còn lại đến từ việc mùa Giáng sinh vi phạm giả định *hoán đổi được* (exchangeability) giữa tập hiệu chỉnh và tập kiểm tra.
- **Gaussian MLE** cho dải P80/P90 **quá rộng** (phủ 0.854 / 0.925), và phủ P50 thấp (0.462). Nguyên nhân là phần dư không chuẩn: độ nhọn dư (excess kurtosis) 6.6 và độ lệch −0.45 (`m3c_residual_stats.csv`). Đuôi dày làm $\hat\sigma$ phình ra, nên các phân vị giữa bị đẩy ra xa. Đây là minh họa trực tiếp cho việc **giả định phân phối sai thì MLE cho kết quả lệch**.
- **XGBoost phân vị** hẹp có hệ thống (phủ 0.846 thay vì 0.90). Độ phủ thiếu nghĩa là ngày nhu cầu vượt mức dự trữ sẽ nhiều hơn mức danh nghĩa, nhưng không suy ra được số lần thiếu tiền tăng theo cùng tỷ lệ: thiếu tiền còn phụ thuộc tồn quỹ mang sang, lịch nạp và chính sách. Tác động thực tế chỉ đo được bằng mô phỏng (Chương 6).

![Hình 5.5](../../reports/figures/m3_quantile_band.png)
**Hình 5.5.** Dự báo điểm và dải P10–P90 của một ATM qua mùa Giáng sinh.

### 5.8 Bài toán phân lớp phụ: cảnh báo ngày đột biến

Tỷ lệ lớp dương (ngày đột biến) là 9.8% ở tập huấn luyện, 10.8% ở tập xác thực và 14.2% ở tập kiểm tra. Đây là bài toán **mất cân bằng lớp**. Mỗi mẫu là một bộ (ATM, ngày gốc, tầm $h$), nên một ngày mục tiêu của một ATM xuất hiện tới 7 lần. Trên tập kiểm tra, 8 451 mẫu dương ứng với 1 338 cặp (ATM, ngày) đột biến khác nhau (trung bình 6.32 mẫu mỗi cặp, rơi vào 70 ngày; `m6_spike_counts.csv`). Các độ đo tính trên mẫu, nên các mẫu không độc lập.

**Bảng 5.8.** Kết quả trên tập kiểm tra. Ngưỡng được chọn trên tập xác thực theo chi phí ($c_{FN} = 5$, $c_{FP} = 1$).

| Mô hình | Ngưỡng | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|---|---|---|---|---|
| Luôn đoán "không đột biến" | – | **0.858** | 0 | 0 | 0 | 0.500 | 0.142 | 0.142 |
| Hồi quy logistic | 0.18 | 0.843 | 0.461 | 0.603 | 0.522 | 0.840 | 0.578 | 0.087 |
| Gaussian Naive Bayes | 0.90 | 0.845 | 0.455 | 0.475 | 0.465 | 0.734 | 0.485 | 0.176 |
| SVM (RBF) | 0.12 | 0.806 | 0.393 | 0.672 | 0.496 | 0.837 | 0.590 | 0.088 |
| Cây quyết định | 0.22 | 0.874 | 0.578 | 0.417 | 0.485 | 0.774 | 0.507 | 0.091 |
| **Random Forest** | 0.18 | 0.837 | 0.453 | **0.726** | **0.557** | **0.883** | **0.654** | **0.080** |

- **Nghịch lý accuracy.** Mô hình luôn đoán lớp đa số đạt accuracy 85.8%, cao hơn hồi quy logistic, SVM và RF, nhưng bỏ sót toàn bộ 8 451 mẫu dương (1 338 ATM-ngày đột biến). Với dữ liệu mất cân bằng, phải dùng Precision/Recall, F1 và PR-AUC. Mức cơ sở của PR-AUC chính là tỷ lệ lớp dương, 0.142.
- **Random Forest** tốt nhất theo mọi độ đo xếp hạng. Ở ngưỡng chọn theo chi phí, RF bắt được 72.5% số mẫu dương, với độ chính xác 45%.
- **Hiệu chỉnh xác suất.**
  - Ngưỡng tối ưu theo chi phí của hồi quy logistic (0.18) và RF (0.18) gần ngưỡng Bayes lý thuyết 0.167. Điều đó *phù hợp* với xác suất được hiệu chỉnh tốt nhưng không chứng minh được, nên notebook 06 đo trực tiếp (Bảng 5.8b).
  - Trên tập xác thực, cả hai hiệu chỉnh khá tốt: ECE 0.014 và 0.017, độ dốc hiệu chỉnh 0.85 và 0.95. Trên tập kiểm tra, tỷ lệ lớp dương tăng từ 10.8% lên 14.2%: hồi quy logistic dự báo thấp (xác suất trung bình 0.120), RF có trung bình gần đúng (0.139) nhưng độ dốc 1.48, tức xác suất bị nén về giữa. ECE tăng lên 0.022 và 0.033. Ngưỡng chọn trên tập xác thực vẫn dùng được, nhưng không nên đọc xác suất dự báo như xác suất thật trong giai đoạn có Giáng sinh.

**Bảng 5.8b.** Độ hiệu chỉnh xác suất (`m6_spike_calibration.csv`; ECE 10 khoảng; độ dốc và hệ số chặn từ hồi quy logistic của nhãn theo logit xác suất, lý tưởng là 1 và 0).

| Mô hình | Tập | Tỷ lệ dương | XS dự báo TB | Brier | ECE | Độ dốc | Hệ số chặn |
|---|---|---|---|---|---|---|---|
| Hồi quy logistic | Xác thực | 0.108 | 0.113 | 0.088 | 0.014 | 0.85 | −0.32 |
| Hồi quy logistic | Kiểm tra | 0.142 | 0.120 | 0.087 | 0.022 | 1.07 | 0.37 |
| Random Forest | Xác thực | 0.108 | 0.122 | 0.088 | 0.017 | 0.95 | −0.24 |
| Random Forest | Kiểm tra | 0.142 | 0.139 | 0.080 | 0.033 | 1.48 | 0.72 |

  - Naive Bayes cần ngưỡng 0.90 và có Brier 0.176, tệ nhất trong các mô hình. Giả định các đặc trưng độc lập có điều kiện bị vi phạm nặng (các độ trễ tương quan mạnh với nhau), nên xác suất dự báo bị đẩy về gần 0 hoặc 1.
- **Diễn giải hồi quy logistic** (tỷ số odds khi đặc trưng tăng 1 độ lệch chuẩn). Lưu ý `days_to_christmas` và `days_since_christmas` bị cắt trong khoảng 0–30, nên giá trị nhỏ nghĩa là gần Giáng sinh.
  - Ngày 26–31 trong tháng (1.49), độ biến động 28 ngày (1.35), thứ Sáu (1.33): làm tăng odds đột biến.
  - `days_to_christmas` (0.66): odds giảm khi còn xa Giáng sinh, tức là **càng gần Giáng sinh, odds đột biến càng cao**.
  - `days_since_christmas` (1.35): odds tăng khi đã qua Giáng sinh lâu hơn, tức là **ngay sau Giáng sinh, odds đột biến thấp**.
  - Ngày lễ (0.79) và nhóm ngày 8–14 trong tháng (0.78): làm giảm odds.

  Ba lưu ý: (1) $C=1$ nghĩa là có phạt L2, nên hệ số là ước lượng MAP chứ không phải MLE, và one-hot đủ mọi mức nên từng hệ số one-hot chỉ có nghĩa tương đối; (2) đặc trưng `sdw_k` nằm trong định nghĩa nhãn nên bị loại khỏi bộ phân lớp; (3) siêu tham số của các bộ phân lớp được cố định (cây sâu 6, RF lá tối thiểu 20, SVM $C=1$).

![Hình 5.6](../../reports/figures/m3d_roc_pr_calibration.png)
**Hình 5.6.** Đường ROC, đường Precision–Recall và đường cong hiệu chỉnh xác suất của 5 bộ phân lớp.

![Hình 5.7](../../reports/figures/m3d_confusion_matrix.png)
**Hình 5.7.** Ma trận nhầm lẫn trên tập kiểm tra.

### 5.9 Khả năng tổng quát hóa

Notebook 05 chạy trên máy cá nhân chứ không chạy trên Kaggle như các notebook khác. Khi chạy lại ở môi trường này, XGBoost huấn luyện trên cả 111 ATM cho WAPE 16.22% thay vì 16.10% ở Bảng 5.2, và độ phủ conformal P80/P90 là 0.772/0.874 thay vì 0.775/0.876. Notebook 06 kiểm tra nguyên nhân (mục 5.10): dữ liệu sạch, lịch lễ và nhãn cụm trên máy trùng hoàn toàn với bản Kaggle, và huấn luyện lại với 4 hay 16 luồng đều cho 16.22%. Đầu vào và cấu hình không phải nguyên nhân; phần lệch còn lại nằm ở khác biệt nền tảng (Linux/Windows, CPU, bản Python và pandas). Để các con số cùng điều kiện, mọi so sánh trong mục này dùng số chạy lại. Bảng nguồn: `reports/tables/m5_*.csv`.

**ATM chưa có trong dữ liệu huấn luyện**

**Bảng 5.9.** Dự báo cho ATM chưa có trong dữ liệu huấn luyện (gộp 5 nhóm, tập kiểm tra NN5, 12 ngày gốc theo tuần; `m5_unseen_overall.csv`)

| Dự báo | WAPE (%), 111 ATM | WAPE (%), bỏ Giáng sinh | Độ lệch (%) |
|---|---|---|---|
| XGBoost, đã thấy ATM | 16.22 | 14.38 | 0.14 |
| XGBoost, ATM chưa thấy | 16.46 | 14.57 | 0.59 |
| TB 8 tuần cùng thứ | 29.01 | 21.74 | 3.27 |
| Seasonal Naive | 30.68 | 22.11 | 1.52 |

**Bảng 5.10.** WAPE (%) của XGBoost theo từng nhóm ATM bị giữ lại (`m5_unseen_by_fold.csv`)

| Nhóm | Số ATM | Đã thấy | Chưa thấy | Chênh lệch |
|---|---|---|---|---|
| 1 | 23 | 14.52 | 14.62 | +0.10 |
| 2 | 22 | 18.13 | 18.64 | +0.50 |
| 3 | 22 | 15.10 | 15.49 | +0.39 |
| 4 | 22 | 17.24 | 17.16 | −0.08 |
| 5 | 22 | 16.47 | 16.78 | +0.32 |

Khi dự báo cho máy chưa từng thấy, WAPE chỉ tăng 0.24 điểm, từ 16.22% lên 16.46%, và vẫn thấp hơn mô hình cơ sở tốt nhất 12.55 điểm (Bảng 5.12). Mức tăng này có ý nghĩa thống kê: ở 9/12 ngày gốc, mô hình đã thấy máy làm tốt hơn. Nhưng về độ lớn, nó nhỏ hơn nhiều so với khoảng cách giữa các mô hình ở Bảng 5.2, và giữ nguyên khi bỏ mùa Giáng sinh (14.38% so với 14.57%). Các nhóm chỉ lệch từ −0.08 đến +0.50 điểm (Bảng 5.10). Như vậy mô hình học được *hình dạng* nhu cầu chung của mạng lưới chứ không học thuộc từng máy, và có thể dùng cho một ATM mới lắp trong cùng mạng lưới, miễn là máy đó đã có ít nhất 8 tuần lịch sử để tính đặc trưng.

**Bộ dữ liệu độc lập (giao dịch tại điểm đối tác gần ATM ở Nga, 2015)**

Lưu ý: đây là giao dịch tại điểm đối tác, không phải lượng rút tại ATM (mục 4.8). "Dữ liệu Nga" bên dưới chỉ chuỗi này.

![Hình 5.8](../../reports/figures/m5_generalization.png)
**Hình 5.8.** Trái: mùa vụ tuần của NN5 và của dữ liệu Nga. Phải: WAPE trên 84 ngày kiểm tra của dữ liệu Nga (12 ngày gốc theo tuần).

**Bảng 5.11.** WAPE (%) trên 84 ngày kiểm tra của dữ liệu Nga, 49 ATM (12 ngày gốc theo tuần và 78 ngày gốc hằng ngày). Độ lệch tính trên ngày gốc theo tuần (`m5_external_overall.csv`).

| Dự báo | WAPE, ngày gốc theo tuần | WAPE, ngày gốc hằng ngày | Độ lệch (%) |
|---|---|---|---|
| Seasonal Naive | 64.71 | 64.20 | 0.69 |
| TB 8 tuần cùng thứ | 50.73 | 50.06 | 0.78 |
| XGBoost NN5 (zero-shot) | 51.25 | 50.76 | 2.39 |
| XGBoost huấn luyện lại | 49.09 | 48.67 | −9.45 |
| XGBoost tinh chỉnh lại | 47.95 | 47.46 | −9.22 |
| Ridge huấn luyện lại | **47.63** | **47.08** | −12.56 |

**Bảng 5.12.** Kiểm định cho hai kiểm tra tổng quát hóa (các mô hình XGBoost trừ khi ghi khác). ΔWAPE âm: A tốt hơn. Bootstrap B = 2000; Holm trong từng họ (`m5_generalization_tests.csv`).

| Họ | So sánh (A − B) | ΔWAPE | CI 95% | Ngày gốc A tốt hơn | $p_{Holm}$ bootstrap | $p_{Holm}$ sign-flip |
|---|---|---|---|---|---|---|
| NN5 | Chưa thấy − đã thấy | +0.24 | [+0.11; +0.36] | 3/12 | 0.002 | 0.007 |
| NN5 | Chưa thấy − TB 8 tuần | −12.55 | [−20.91; −6.70] | 12/12 | 0.002 | 0.001 |
| Nga | Zero-shot − TB 8 tuần | +0.52 | [−0.43; +1.48] | 5/12 | 0.594 | 0.583 |
| Nga | Huấn luyện lại − TB 8 tuần | −1.64 | [−2.47; −0.89] | 11/12 | 0.006 | 0.010 |
| Nga | Zero-shot − huấn luyện lại | +2.16 | [+1.24; +3.12] | 1/12 | 0.006 | 0.010 |
| Nga | Huấn luyện lại − Ridge | +1.45 | [+0.85; +2.18] | 0/12 | 0.006 | 0.003 |
| Nga | Tinh chỉnh lại − TB 8 tuần | −2.78 | [−3.56; −2.10] | 12/12 | 0.006 | 0.003 |
| Nga | Tinh chỉnh lại − Ridge | +0.31 | [−0.25; +0.95] | 5/12 | 0.594 | 0.583 |

**Mô hình của NN5 không dùng thẳng được.** Dùng nguyên XGBoost huấn luyện trên NN5 thì WAPE là 51.25%, không khác có ý nghĩa so với trung bình 8 tuần cùng thứ (50.73%, $p_{Holm} = 0.594$). Hình 5.8 (trái) cho thấy lý do dễ thấy nhất: nhu cầu ở Nga gần như phẳng từ thứ Hai đến thứ Sáu rồi giảm vào cuối tuần, trong khi NN5 có đỉnh rõ vào thứ Sáu và thứ Bảy. Mô hình đã học quan hệ giữa thứ và nhu cầu của NN5, nên không mang sang được.

**Quy trình thì dùng lại được, nhưng mức cải thiện nhỏ hơn nhiều.** Huấn luyện lại đúng quy trình trên dữ liệu Nga cho WAPE 49.09%. Tinh chỉnh lại siêu tham số trên 28 ngày xác thực cho 47.95%, tốt hơn mô hình cơ sở 2.78 điểm ở cả 12/12 ngày gốc. Cấu hình chọn được có độ sâu 8, `min_child_weight` 100, không lấy mẫu dòng và cột, tốc độ học 0.05 và 200 cây (`m5_external_xgb_tuning.csv`). Mức cải thiện này nhỏ hơn rất nhiều so với 12.91 điểm trên NN5 (Bảng 5.3). Nguyên nhân có thể gồm: đây là loại giao dịch khác với rút tiền ATM; dữ liệu Nga nhiễu hơn hẳn (hệ số biến thiên trung vị 0.96 so với tối đa 0.60 ở NN5) và chỉ có 177 ngày huấn luyện, chưa đủ một năm để học mùa vụ theo năm.

**Thứ tự mô hình không giữ nguyên.** Trên dữ liệu Nga, Ridge huấn luyện lại (47.63%) tốt hơn XGBoost giữ siêu tham số của NN5 1.45 điểm, và ngang XGBoost đã tinh chỉnh lại (chênh 0.31 điểm, $p_{Holm} = 0.594$). Với ít dữ liệu và nhiều nhiễu, lợi thế của mô hình phi tuyến ở NN5 gần như biến mất. Cả ba mô hình huấn luyện trên dữ liệu Nga đều dự báo thấp có hệ thống, độ lệch từ −9 đến −13%, khác hẳn mức dưới 0.5% trên NN5. Một nguyên nhân có thể là phân phối nhu cầu lệch phải: XGBoost dùng mất mát L1 nên dự báo gần trung vị, mà trung vị thấp hơn trung bình. Nhóm chưa kiểm chứng giả thuyết này. Nếu một chuỗi rút tiền ATM có cùng kiểu sai lệch, dự báo thấp có hệ thống sẽ làm tăng rủi ro thiếu tiền; nhóm không chạy mô phỏng tiếp quỹ trên dữ liệu này nên chưa đo được tác động đó. Dải dự báo đã hiệu chỉnh lại (Bảng 5.13) là cách giảm rủi ro được đề xuất.

**Bảng 5.13.** Độ phủ và mất mát phân vị của dải conformal trên tập kiểm tra (ngày gốc hằng ngày; `m5_external_quantile.csv`)

| Cách tạo dải | Phủ P50 | Phủ P80 | Phủ P90 | sPinball 0.8 (%) | sPinball 0.9 (%) |
|---|---|---|---|---|---|
| Lý tưởng | 0.50 | 0.80 | 0.90 | – | – |
| NN5, bảng conformal của NN5 (tham chiếu) | 0.497 | 0.772 | 0.874 | 6.24 | 4.35 |
| Nga, dùng nguyên bảng của NN5 | 0.598 | 0.670 | 0.711 | 22.77 | 19.53 |
| Nga, hiệu chỉnh lại trên 28 ngày xác thực | 0.451 | **0.790** | **0.897** | **21.35** | **15.47** |

**Dải dự báo phải được hiệu chỉnh lại.** Dùng nguyên bảng phần dư của NN5 thì P90 chỉ phủ 71.1% số ngày, vì sai số ở Nga lớn hơn nhiều so với lúc hiệu chỉnh. Hiệu chỉnh lại trên 28 ngày xác thực đưa độ phủ P80 và P90 về 0.790 và 0.897, sát mức danh nghĩa. Kết quả này lặp lại kết luận ở mục 5.7 và RQ3: mô hình bất định phải được hiệu chỉnh trên chính dữ liệu và mô hình sinh ra nó. Riêng P50 phủ 0.451, khớp với việc mô hình dự báo thấp.

**Kết luận về khả năng tổng quát hóa.** Trong cùng một mạng lưới, mô hình tổng quát hóa tốt sang ATM chưa thấy. Sang một chuỗi giao dịch khác loại ở một quốc gia và thời kỳ khác, các trọng số đã học không còn dùng được, nhưng quy trình (đặc trưng không rò rỉ, chuẩn hóa theo máy, kiểm định chéo theo thời gian, conformal) vẫn cho mô hình tốt hơn mô hình cơ sở một cách có ý nghĩa sau khi huấn luyện và hiệu chỉnh lại trên dữ liệu địa phương. Nhóm chưa có bộ dữ liệu rút tiền ATM thứ hai, cũng chưa có dữ liệu ATM của Việt Nam, nên kết quả này không chứng minh được hiệu quả ở Việt Nam; bằng chứng trực tiếp nhất về khả năng tổng quát hóa vẫn là kiểm tra trên ATM chưa thấy. Điều nó cho thấy là muốn áp dụng ở Việt Nam phải huấn luyện lại, tinh chỉnh lại và hiệu chỉnh lại dải dự báo trên dữ liệu trong nước, với lịch Tết và chu kỳ lương của Việt Nam, chứ không thể dùng thẳng mô hình của NN5.

### 5.10 Môi trường chạy và chi phí tính toán (notebook 06)

**Bảng 5.14.** Phiên bản thư viện ở hai môi trường (`m6_env_versions.csv`).

| Thành phần | Kaggle | Máy cá nhân |
|---|---|---|
| Python | 3.13.18 | 3.13.3 |
| numpy | 2.1.3 | 2.1.3 |
| pandas | 2.3.3 | 2.2.3 |
| scikit-learn | 1.6.1 | 1.7.2 |
| xgboost | 3.4.1 | 3.4.1 |
| holidays | 0.107 | 0.109 |
| statsmodels | 0.15.0 | 0.15.0 |
| torch | 2.11.0 (CUDA, Tesla T4) | 2.12.0 (CPU) |
| Phần cứng | 4 nhân CPU (03), GPU T4 (03b) | CPU Intel 16 luồng |

Dữ liệu sạch, lịch lễ và nhãn cụm K-Means tính trên máy trùng hoàn toàn với bản Kaggle (chênh 0, chỉ số Rand hiệu chỉnh bằng 1). Huấn luyện lại XGBoost với cụm của Kaggle cho 16.215% (16 luồng) và 16.221% (4 luồng như Kaggle), so với 16.10% trên Kaggle (`m6_env_refit.csv`). Số luồng chỉ đổi WAPE ở chữ số thứ ba; phần lệch còn lại nằm ở khác biệt nền tảng, có thể làm thứ tự cộng số thực khi XGBoost dựng histogram khác đi. Nhóm không tách riêng được từng yếu tố vì không đổi được môi trường Kaggle.

**Bảng 5.15.** Chi phí tính toán tách theo ba phần (`m6_compute_cost.csv`). Tinh chỉnh: tổng thời gian kiểm định chéo trên Kaggle. Fit một lần và suy luận: đo trên cùng máy cá nhân, fit trên huấn luyện + xác thực (434 936 dòng), suy luận trên 12 ngày gốc theo tuần / 78 ngày gốc hằng ngày (60 606 dòng). KNN và SVR tự lấy mẫu con 60 000 / 15 000 dòng. LSTM, TCN: thời gian một epoch đo qua 2 epoch (15.7 và 26.6 giây) nhân số epoch khi huấn luyện lại (30 và 57), một seed.

| Mô hình | Số lần fit khi tinh chỉnh | Tinh chỉnh (giây, Kaggle) | Fit một lần (giây) | Suy luận (giây): 12 / 78 ngày gốc |
|---|---|---|---|---|
| OLS | – | – | 1.42 | 0.02 / 0.10 |
| Ridge | 4 cấu hình × 4 fold | 15 | 0.89 | 0.02 / 0.08 |
| KNN | 6 × 4 | 356 | 0.16 | 0.77 / 3.28 |
| Cây quyết định | 6 × 4 | 374 | 14.36 | 0.01 / 0.02 |
| SVR | 5 × 4 | 1 573 | 7.36 | 9.18 / 59.22 |
| Random Forest | 4 × 4 | 993 | 52.04 | 0.10 / 0.20 |
| XGBoost | 12 × 4 | 1 012 | 7.24 | 0.02 / 0.06 |
| LSTM | 3 seed, dừng sớm | 101 (GPU) | ≈ 471 | 0.05 / 0.30 |
| TCN | 3 seed, dừng sớm | 189 (GPU) | ≈ 1 517 | 0.04 / 0.30 |

Phần lớn chi phí nằm ở tinh chỉnh: XGBoost cần 48 lần fit (1 012 giây), trong khi một lần fit chỉ mất 7.2 giây và suy luận cả tập kiểm tra hằng ngày mất 0.06 giây. KNN fit gần như tức thì nhưng suy luận chậm hơn XGBoost khoảng 50 lần; SVR chậm nhất khi suy luận. Trên CPU, LSTM và TCN tốn vài phút đến hơn 25 phút cho một lần huấn luyện, nên notebook 03b chạy trên GPU.
