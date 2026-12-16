## Chương 4. Phương pháp

### 4.1 Tạo mẫu theo chiến lược Direct

Mỗi mẫu là một bộ (ATM $i$, ngày gốc $t_0$, tầm dự báo $h$), với $h = 1..7$. Một **mô hình global** duy nhất được huấn luyện cho cả 111 ATM và 7 tầm dự báo, trong đó $h$ là một đặc trưng. Nhãn được chuẩn hóa:

$$y = \frac{Y_{i,t_0+h}}{s_{i,t_0}}, \qquad s_{i,t_0} = \text{trung bình 28 ngày đến hết } t_0 .$$

Dự báo trả về đơn vị gốc bằng cách nhân lại với $s_{i,t_0}$. Nhờ chuẩn hóa, ATM lớn và ATM nhỏ có cùng thang đo, và mô hình học được **hình dạng** của nhu cầu thay vì mức tuyệt đối.

**Bảng 4.1.** Các nhóm đặc trưng (khoảng 40 đặc trưng; chỉ dùng dữ liệu đến hết ngày $t_0$, trừ lịch của ngày mục tiêu vì lịch biết trước)

| Nhóm | Đặc trưng |
|---|---|
| Độ trễ cùng thứ | `sdw_k` $= Y_{t_0+h-7k}$ với $k = 1..8$; trung bình `sdw_mean_4`, `sdw_mean_8`. Vì $h \le 7$ nên luôn có $t_0+h-7k \le t_0$ |
| Độ trễ gần ngày gốc | `lag_o{k}` $= Y_{t_0-k}$, với $k \in \{0..6, 13, 27\}$ |
| Thống kê cửa sổ trượt | Trung bình, độ lệch chuẩn, trung vị trên 7, 14, 28 ngày đến $t_0$ |
| Lịch của ngày mục tiêu | Thứ, ngày trong tháng, tháng, cuối tuần, lễ của Anh, số ngày đến hoặc từ lễ gần nhất, số ngày đến hoặc từ Giáng sinh |
| Định danh | Cụm K-Means (one-hot); mã ATM (tùy chọn, do bước tinh chỉnh quyết định) |

**Chống rò rỉ dữ liệu** được kiểm tra bằng unit test:
1. Đặt $Y_t = t$, rồi kiểm tra mọi đặc trưng đều mang chỉ số ngày $\le t_0$.
2. Thay toàn bộ dữ liệu sau $t_0$ bằng giá trị ngẫu nhiên, rồi kiểm tra đặc trưng không đổi.
3. Kiểm tra tương tự cho cửa sổ đầu vào 56 ngày của LSTM và TCN.

Bộ test gồm 43 test, tất cả đều đạt.

### 4.2 Các mô hình hồi quy

**Bảng 4.2.** Mô hình so sánh. Tất cả dùng cùng tập đặc trưng và cùng khung đánh giá.

| Nhóm | Mô hình | Ghi chú triển khai |
|---|---|---|
| Mô hình cơ sở | Seasonal Naive ($\hat y_{t_0+h} = y_{t_0+h-7}$); trung bình 8 tuần cùng thứ | Không học |
| Môn học — tuyến tính (Slide 2) | Hồi quy tuyến tính OLS; Ridge | Đặc trưng chuẩn hóa z-score; OLS được giải bằng nghiệm đóng và bằng gradient descent tự cài (mục 5.5) |
| Môn học — dựa trên khoảng cách (Slide 4) | KNN hồi quy, trọng số theo nghịch đảo khoảng cách | Lấy mẫu con 60 000 dòng để giới hạn chi phí dự đoán |
| Môn học — cây (Slide 6) | Cây quyết định CART; Random Forest | RF dùng `max_features` < 1 để giảm tương quan giữa các cây |
| Môn học — kernel (Slide 7) | SVR với kernel RBF | Lấy mẫu con 15 000 dòng, vì chi phí kernel là $O(n^2)$ |
| Boosting | XGBoost, hàm mất mát L1 (`reg:absoluteerror`) | Hàm mất mát L1 khớp với WAPE và với hàm mất mát của mạng DL |
| Thống kê | SARIMA(1,0,1)(0,1,1)₇; ETS Holt–Winters | Fit riêng từng ATM, chỉ trên mạng lưới 20 ATM |
| Ngoài chương trình — DL | LSTM 2 lớp; TCN (tích chập nhân quả, độ giãn 1–16) | Xem mục 4.4 |

### 4.3 Tinh chỉnh siêu tham số bằng kiểm định chéo theo thời gian

K-fold ngẫu nhiên không dùng được cho chuỗi thời gian, vì sẽ dùng tương lai để dự báo quá khứ [18]. Đề tài dùng **kiểm định chéo cửa sổ mở rộng** (expanding window) với 4 fold, mỗi fold 56 ngày:

| Fold | Đoạn xác thực | Đặc điểm |
|---|---|---|
| 1 | 1996-11-26 → 1997-01-20 | Chứa Giáng sinh 1996 |
| 2 | 1997-03-25 → 1997-05-19 | Mùa xuân, có lễ Phục sinh |
| 3 | 1997-07-22 → 1997-09-15 | Mùa hè |
| 4 | 1997-10-21 → 1997-12-15 | Chính là tập xác thực |

Ở mỗi fold, mô hình được huấn luyện trên mọi ngày gốc có ngày mục tiêu nằm trước đoạn xác thực, rồi được chấm WAPE trên đoạn xác thực. Siêu tham số được chọn theo **WAPE CV trung bình 4 fold**. Tập kiểm tra và tập mô phỏng không bao giờ được dùng ở bước này.
- XGBoost: tìm kiếm ngẫu nhiên 12 cấu hình (độ sâu, `min_child_weight`, subsample, colsample, tốc độ học, số cây, có dùng mã ATM hay không).
- Random Forest: lưới 4 cấu hình.
- Ridge ($\alpha$), KNN ($k$), cây quyết định (độ sâu), SVR ($C$): lưới một chiều, đồng thời vẽ **đường cong xác thực** (validation curve).

Sau khi chọn xong, mô hình được huấn luyện lại trên tập huấn luyện cộng tập xác thực, rồi được đánh giá trên tập kiểm tra.

### 4.4 Mô hình học sâu (ngoài chương trình)

Cả hai mạng đều là mô hình global cho 111 ATM, cài bằng PyTorch và huấn luyện trên GPU của Kaggle.
- **Đầu vào:** cửa sổ 56 ngày đã chuẩn hóa đến $t_0$; lịch của 7 ngày mục tiêu; vector nhúng của ATM.
- **Đầu ra:** 7 giá trị cùng lúc (kiểu MIMO). Mạng dự báo **nền mùa vụ** (trung bình 4 tuần cùng thứ) cộng một **phần hiệu chỉnh** do mạng học. Thiết kế phần dư này giúp mạng không phải học lại chu kỳ tuần từ đầu.
- **Huấn luyện:** hàm mất mát L1 có mặt nạ cho ô khuyết, Adam (tốc độ học $10^{-3}$, weight decay $10^{-4}$), batch 512, tối đa 80 epoch.
  - Dừng sớm theo L1 trên tập xác thực, với patience 10.
  - Tổ hợp 3 seed cho mỗi kiến trúc.
- **Huấn luyện lại** trên tập huấn luyện cộng tập xác thực: mỗi seed chạy đúng số epoch tốt nhất của nó, và lặp lại đúng lịch giảm tốc độ học đã ghi lại ở lần chạy có dừng sớm.

Ngoài ra có một tổ hợp ML+DL, `ens_xgb_lstm`, là trung bình của XGBoost và LSTM.

### 4.5 Dự báo phân vị

Phần ra quyết định cần biết nhu cầu **có thể cao đến đâu**, không chỉ giá trị kỳ vọng. Đề tài thử ba cách lấy phân vị $q \in \{0.5, 0.8, 0.9\}$:
1. **XGBoost phân vị:** huấn luyện trực tiếp với mất mát phân vị (pinball).
2. **Conformal:** dự báo điểm XGBoost cộng phân vị thực nghiệm của phần dư chuẩn hóa. Phần dư được lấy trên tập xác thực với mọi ngày gốc, tách theo từng $h$.
3. **Gaussian MLE (mô hình xác suất, Slide 5):** giả định phần dư chuẩn hóa $\sim \mathcal N(\mu_h, \sigma_h^2)$, ước lượng $\mu_h, \sigma_h$ bằng hợp lý cực đại, rồi lấy phân vị bằng $\mu_h + \sigma_h\Phi^{-1}(q)$.

### 4.6 Bài toán phân lớp phụ: cảnh báo ngày nhu cầu đột biến

Nhãn của bài toán:

$$z = \mathbb 1\left[Y_{t_0+h} > 1.3 \times \texttt{sdw\_mean\_8}\right],$$

tức là nhu cầu vượt 30% so với mức thường lệ của cùng thứ đó. Nhãn được sinh tự động và dùng cùng đặc trưng với bài toán hồi quy.
- **Mô hình:** hồi quy logistic (mô hình chính, dễ diễn giải bằng tỷ số odds), Gaussian Naive Bayes, SVM kernel RBF, cây quyết định, Random Forest, và mô hình luôn đoán lớp đa số để đối chiếu.
- **Chọn ngưỡng** trên tập xác thực theo hai tiêu chí: F1 lớn nhất, hoặc chi phí kỳ vọng nhỏ nhất với chi phí bỏ sót $c_{FN} = 5$ và chi phí báo động giả $c_{FP} = 1$. Với mô hình đã hiệu chỉnh tốt, ngưỡng tối ưu theo lý thuyết quyết định Bayes là $c_{FP}/(c_{FP}+c_{FN}) = 0.167$.
- **Độ đo:** ma trận nhầm lẫn, accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Brier score, đường cong hiệu chỉnh xác suất.

### 4.7 Đánh giá

- **Kiểm tra ngược với ngày gốc trượt:** 12 ngày gốc theo tuần trong tập kiểm tra, và một bản với ngày gốc hằng ngày.
- **Các góc nhìn báo cáo:**
  - toàn bộ 111 ATM;
  - bỏ mùa Giáng sinh;
  - mạng lưới 20 ATM;
  - "ngày gốc sạch" (từ 1998-02-01), loại các cửa sổ đầu vào bị Giáng sinh làm nhiễu.
- **Độ đo:** WAPE (chính) $= \sum|y-\hat y| / \sum|y|$, MAE, RMSE, sMAPE, độ lệch (bias); mất mát phân vị và độ phủ cho dự báo phân vị.
- **Kiểm định thống kê** (so sánh từng cặp mô hình):
  - **Bootstrap ghép cặp** theo ngày gốc, B = 2000, khoảng tin cậy 95%, p-value hiệu chỉnh +1.
  - **Kiểm định đổi dấu chính xác** (sign-flip) trên 12 ngày gốc.
  - **Diebold–Mariano** trên 84 ngày: phương sai dài hạn ước lượng theo Newey–West (trễ 6), có hiệu chỉnh mẫu nhỏ HLN.
  - Mọi họ kiểm định đều được hiệu chỉnh đa so sánh bằng phương pháp **Holm** [16].

### 4.8 Kiểm tra khả năng tổng quát hóa

Mọi kết quả ở chương 5 trước mục 5.9 đều đo trên đúng 111 ATM mà mô hình đã học, trong cùng một giai đoạn và một quốc gia. Để biết mô hình còn dùng được ở chỗ khác hay không, nhóm làm thêm hai kiểm tra trong notebook 05. Cả hai giữ nguyên quy trình tạo đặc trưng ở mục 4.1, và tập kiểm tra của mỗi bộ dữ liệu không được dùng để huấn luyện hay chọn tham số.

**ATM chưa có trong dữ liệu huấn luyện.** 111 ATM được chia ngẫu nhiên (seed 42) thành 5 nhóm, mỗi nhóm 22–23 máy. Mỗi lần, XGBoost với siêu tham số đã chọn ở mục 4.3 được huấn luyện trên giai đoạn huấn luyện và xác thực của 4 nhóm, rồi dự báo cho nhóm còn lại trên tập kiểm tra (12 ngày gốc theo tuần). Máy bị giữ lại không góp dòng huấn luyện nào. Cụm K-Means của nó được gán theo tâm cụm học từ các máy còn lại, dựa trên hồ sơ nhu cầu của chính nó trong giai đoạn huấn luyện. Làm được như vậy là nhờ mô hình cuối không dùng mã ATM và mọi đặc trưng đã được chuẩn hóa theo mức của từng máy. Đối chứng là XGBoost huấn luyện trên cả 111 máy, chấm điểm trên đúng các dòng đó.

**Bộ dữ liệu độc lập.** Nhóm dùng tệp `kaggle_partners_2015_2016.csv` của cuộc thi Kaggle "Tinkoff ATM Competition" [19]. Theo trang mô tả dữ liệu của cuộc thi, tệp này ghi các giao dịch thực hiện **tại các điểm đối tác của ngân hàng gần ATM**, không phải lượng tiền rút tại chính ATM. Mỗi dòng gồm mã ATM, ngày (`trxn_date`), tổng giá trị (`trxn_amt_rub`) và số giao dịch (`trxn_cnt`) trong năm 2015. Tệp `train_kaggle.csv` của cuộc thi không dùng được: nó bị cắt ở 1 048 575 dòng và các loại giao dịch không có nhãn. Vì vậy phần này kiểm tra xem **quy trình** dự báo có chuyển được sang một chuỗi giao dịch khác loại hay không, chứ không phải kiểm tra trên một mạng ATM thứ hai. Thang giá trị không được công bố (ví dụ 13.97 cho 9 giao dịch), nên phần này chỉ dùng các độ đo không phụ thuộc thang đo như WAPE và độ phủ. Kaggle không đánh số phiên bản cho dữ liệu này, nên ngày tải, kích thước và mã SHA-256 của tệp được ghi ở tài liệu tham khảo. Ngày không có bản ghi được coi là khuyết chứ không phải bằng 0, và được điền bằng đúng quy trình chỉ dùng quá khứ như với NN5. Lịch lễ là lịch của Nga.

**Bảng 4.3.** So sánh NN5 với bộ dữ liệu độc lập. Mùa vụ tuần là nhu cầu chuẩn hóa theo trung bình của từng ATM, tính trên giai đoạn huấn luyện và xác thực.

| Thuộc tính | NN5 | Giao dịch đối tác (Nga) |
|---|---|---|
| Thời gian | 1996-03-19 – 1998-05-18 (791 ngày) | 2015-01-01 – 2015-10-16 (289 ngày) |
| Số ATM dùng | 111 | 49 trên 104 ATM trong tệp (giữ máy có dữ liệu ở ít nhất 90% số ngày) |
| Ô khuyết được điền | 1.91% số ô, cùng 419 ô bằng 0 | 3.30% số ô của 49 máy được giữ |
| Hệ số biến thiên theo máy | 0.28 – 0.60 | 0.67 – 2.53 (trung vị 0.96) |
| Mùa vụ tuần | Đỉnh thứ Sáu (1.50), thứ Bảy (1.30) | Thứ Hai – thứ Sáu quanh 1.06–1.11; thứ Bảy 0.84; Chủ nhật 0.73 |
| Chia thời gian | 581 / 56 / 84 / 70 ngày | Huấn luyện 177 ngày (đến 06-26), xác thực 28 ngày (06-27 – 07-24), kiểm tra 84 ngày (07-25 – 10-16, 12 ngày gốc theo tuần, không có ngày lễ) |

Một vài ATM không có bản ghi trong mấy ngày đầu năm 2015, khi chưa có quá khứ để điền. Vì vậy 51 dòng huấn luyện sớm nhất thiếu giá trị `sdw_8` và bị bỏ, còn lại 48 488 dòng; các dòng của tập kiểm tra đều đủ. Trên bộ dữ liệu này nhóm so sáu dự báo:
- hai mô hình cơ sở: Seasonal Naive và trung bình 8 tuần cùng thứ;
- XGBoost của NN5 dùng nguyên (*zero-shot*): không huấn luyện lại, chỉ tính đặc trưng với lịch Nga và gán cụm theo tâm cụm của NN5;
- XGBoost huấn luyện lại trên giai đoạn huấn luyện và xác thực của dữ liệu Nga, giữ siêu tham số của NN5;
- XGBoost tinh chỉnh lại: tìm kiếm ngẫu nhiên 12 cấu hình trong cùng không gian ở mục 4.3, chấm bằng 28 ngày xác thực của dữ liệu Nga, rồi huấn luyện lại trên huấn luyện cộng xác thực;
- Ridge huấn luyện lại ($\alpha = 10^4$ như NN5).

Dải dự báo conformal được kiểm tra theo hai cách: dùng nguyên bảng phần dư của NN5, hoặc hiệu chỉnh lại trên 28 ngày xác thực của dữ liệu Nga. Chênh lệch giữa các mô hình được kiểm định bằng bootstrap ghép cặp và kiểm định đổi dấu theo 12 ngày gốc, hiệu chỉnh Holm trong từng họ so sánh.

### 4.9 Từ dự báo đến quyết định

1. **Kịch bản nhu cầu.** Lấy 300 kịch bản bằng cách bootstrap các khối phần dư 7 ngày ngoài mẫu (phần dư của dự báo trên tập kiểm tra, với ngày gốc hằng ngày). Phần dư ở dạng cộng, chuẩn hóa theo mức nền của ATM trên tập huấn luyện.
2. **Nhu cầu lập kế hoạch:**
   $$D^{\text{eff}}_k = Q_q(C_k) - Q_q(C_{k-1}),$$
   trong đó $C_k$ là nhu cầu tích lũy đến ngày $k$. Cách này tránh việc cộng P90 của từng ngày, vốn cho dự trữ quá lớn.
3. **Phân bổ một kỳ:** MILP phân bổ ngân sách $B$ cho các ATM. Ràng buộc gồm sức chứa và biến nhị phân "có tiếp quỹ hay không"; hàm mục tiêu là chi phí thiếu tiền, chi phí giữ tiền và chi phí cố định.
4. **Lập kế hoạch cuốn chiếu nhiều kỳ:** MILP cho 7 ngày tới.
   - Ràng buộc: cân bằng tồn quỹ, thời gian giao $L$, sức chứa, ngân sách mỗi ngày, giờ làm của tổ áp tải, số lượt tối đa (tùy chọn).
   - Chỉ thực thi quyết định của ngày đầu, rồi giải lại vào ngày hôm sau.
   - Bộ giải HiGHS, giới hạn 3 giây, gap 2%.
5. **Mô phỏng 70 ngày** trên tập holdout. Trình tự mỗi ngày: chuyến đến → nhu cầu thật phát sinh → ghi nhận thiếu tiền → chính sách quyết định chỉ bằng dự báo lập tại ngày đó. Một assert chặn mọi trường hợp nhìn trước tương lai.

**Bảng 4.4.** Năm chính sách và sáu kịch bản

| Chính sách | Mô tả |
|---|---|
| P1 | Chia đều ngân sách, luân phiên nhóm ATM |
| P2 | Điểm đặt hàng lại (ROP) với dự báo trung bình 8 tuần cùng thứ: chính sách truyền thống. Hệ số an toàn $z$ và số ngày phủ $c$ tinh chỉnh trên giai đoạn kiểm tra |
| P3 | ROP với dự báo XGBoost, tinh chỉnh $z$ và $c$ như P2 |
| P2d, P3d | P2 và P3 ở cấu hình mặc định ($z = 1.645$, $c = 4$), chỉ để đối chiếu |
| P4 | Dự báo XGBoost + kịch bản sai số + MILP cuốn chiếu: **chính sách đề xuất** |
| P* | MILP cuốn chiếu với dự báo hoàn hảo, chỉ để tham chiếu. P* không phải cận dưới tuyệt đối, vì chỉ nhìn trước 7 ngày và bị giới hạn thời gian giải |

| Kịch bản | S1 bình thường | S2 nhu cầu +20% | S3 20% ATM đột biến ×2 trong 3 ngày | S4 ngân sách −30% | S5 thời gian giao 2 ngày | S6 tối đa 5 lượt/ngày |
|---|---|---|---|---|---|---|

Dữ liệu vận hành được sinh với 5 seed:
- Sức chứa bằng 4–6 ngày nhu cầu.
- $h$ tương ứng chi phí vốn 6%/năm, $p = 0.05$ (tức $p/h \approx 300$), $f = 2$ mVND mỗi lượt.
- Ngân sách mỗi ngày bằng 1.25 lần nhu cầu trung bình mỗi ngày của mạng lưới trong giai đoạn huấn luyện.
- Thí nghiệm RQ3 nâng giới hạn thời gian giải lên 6 giây, để nhiễu của bộ giải không lẫn với chất lượng dự báo.

Mọi tham số nằm trong `config/simulation.yaml`.
