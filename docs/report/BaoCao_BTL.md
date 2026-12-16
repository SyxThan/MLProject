# Xây dựng hệ thống dự báo nhu cầu tiền mặt và tối ưu hóa phân bổ nguồn tiền cho mạng lưới ATM sử dụng Machine Learning

*ML-Based ATM Cash Demand Forecasting and Budget-Constrained Cash Allocation Optimization*

Bài tập lớn môn Học máy — Giảng viên: TS. Nguyễn Xuân Đức — Học viện Công nghệ Bưu chính Viễn thông

Nhóm thực hiện: ……………………………… Ngày nộp: ……………

> **Về số liệu.** Mọi con số trong báo cáo được sinh từ code. Tám notebook (`01`, `02`, `03`, `03b`, `03c`, `03d`, `04a`, `04b`) được chạy trên Kaggle; notebook `05` (kiểm tra tổng quát hóa) được thêm sau phản biện và chạy trên máy cá nhân. Kết quả lưu ở `reports/tables/`, và bảng tổng hợp đầy đủ được sinh tự động vào `docs/KetQua_Kaggle.md`. Dữ liệu nhu cầu là dữ liệu thật (NN5). Dữ liệu vận hành (sức chứa, tồn quỹ, chi phí, năng lực áp tải) là **mô phỏng**, đơn vị "triệu VND mô phỏng" (mVND), không phải số liệu ngân hàng thật.

## Tóm tắt

Đề tài xây dựng chuỗi **dự báo → phân bổ → tiếp quỹ → chi phí/mức phục vụ** cho mạng lưới ATM trên bộ dữ liệu NN5 (111 ATM tại Anh, 791 ngày).

**Phần học máy:**
- Bài toán hồi quy dự báo nhu cầu 1–7 ngày tới, theo chiến lược Direct, không rò rỉ dữ liệu.
- So sánh trong cùng một khung đánh giá:
  - toàn bộ các mô hình hồi quy của môn học: hồi quy tuyến tính, Ridge, KNN, cây quyết định, SVR, Random Forest;
  - XGBoost;
  - hai mô hình thống kê: SARIMA, ETS;
  - hai mô hình học sâu ngoài chương trình: LSTM, TCN.
- Siêu tham số được chọn bằng kiểm định chéo theo thời gian (4 fold).
- Mô hình tốt nhất là XGBoost, với WAPE 16.10% trên tập kiểm tra, so với 30.68% của mô hình cơ sở Seasonal Naive. XGBoost tốt hơn có ý nghĩa thống kê (sau hiệu chỉnh Holm) so với mọi mô hình của học phần và các mô hình cơ sở; khác biệt với TCN và tổ hợp XGBoost + LSTM không có ý nghĩa thống kê.
- TCN đạt WAPE 18.01%, kém XGBoost nhưng khác biệt không còn ý nghĩa sau hiệu chỉnh. Trên 5 ngày gốc không chịu ảnh hưởng của Giáng sinh, TCN ngang XGBoost (14.02% so với 14.25%); góc nhìn này được đặt ra sau khi xem kết quả và không có kiểm định.
- Bài toán phân lớp phụ "ngày nhu cầu đột biến" minh họa nghịch lý accuracy. Random Forest đạt PR-AUC 0.654; mô hình luôn đoán lớp đa số đạt accuracy 85.8% nhưng không bắt được ngày đột biến nào.

**Phần ra quyết định:**
- Dự báo XGBoost cùng các kịch bản sai số được đưa vào một MILP lập kế hoạch cuốn chiếu.
- Khi đường cơ sở ROP được tinh chỉnh trên giai đoạn kiểm tra, chính sách này không rẻ nhất ở kịch bản cơ sở (đắt hơn ROP 2.4 ± 1.1%), nhưng phục vụ tốt hơn và giữ ít hơn 19% tiền nhàn rỗi. Khi tài nguyên chung bị bó (nhu cầu +20%, ngân sách −30%, giới hạn số lượt), chính sách này rẻ nhất, thấp hơn ROP đã tinh chỉnh 5.3–12.0%.
- Thí nghiệm 2×2 cho thấy chi phí tăng gần như đơn điệu theo WAPE (Spearman 0.98) khi mỗi mô hình dùng phân phối sai số của chính nó.

## Bảng thuật ngữ và ký hiệu

Quy ước: lần đầu xuất hiện ghi "thuật ngữ tiếng Việt (English)", sau đó chỉ dùng tiếng Việt. Từ "kiểm định" chỉ dùng cho **kiểm định thống kê**.

| Tiếng Anh | Trong báo cáo |
|---|---|
| train / validation / test set | tập huấn luyện / tập xác thực / tập kiểm tra |
| feature, hyperparameter | đặc trưng, siêu tham số |
| overfitting / underfitting | quá khớp / chưa khớp |
| cross-validation (CV) | kiểm định chéo |
| early stopping | dừng sớm |
| baseline | mô hình cơ sở |
| leakage | rò rỉ dữ liệu |
| rolling-origin backtest | kiểm tra ngược với ngày gốc trượt |
| origin, horizon | ngày gốc $t_0$, tầm dự báo $h$ |
| pinball loss, coverage | mất mát phân vị, độ phủ |
| service level | mức phục vụ |
| rolling horizon | kế hoạch cuốn chiếu |
| oracle | dự báo hoàn hảo |

| Ký hiệu | Ý nghĩa |
|---|---|
| $y_{i,t}$, $\hat y_{i,t}$ | nhu cầu thật và nhu cầu dự báo của ATM $i$, ngày $t$ |
| $t_0$, $h$ | ngày gốc (ngày cuối có dữ liệu) và tầm dự báo, $h = 1..7$ |
| $s_{i,t_0}$ | mức chuẩn hóa: trung bình 28 ngày quá khứ của ATM $i$ |
| $K_i$, $I_i$ | sức chứa và tồn quỹ của ATM $i$ |
| $x_i$ / $r_{ik}$, $u_i$ | lượng nạp; nhu cầu không được đáp ứng |
| $p$, $h$, $f$ | chi phí thiếu tiền, chi phí giữ tiền (mỗi mVND·ngày), chi phí cố định mỗi lượt |
| $B$, $L$, $q$ | ngân sách xuất quỹ mỗi ngày, thời gian giao (ngày), phân vị lập kế hoạch |

---

## Chương 1. Giới thiệu

### 1.1 Bối cảnh
Một mạng lưới ATM phải cân bằng hai rủi ro ngược chiều:
- **Nạp quá ít:** ATM hết tiền, khách không rút được, ngân hàng mất uy tín.
- **Nạp quá nhiều:** vốn nằm im trong máy (chi phí cơ hội), và phải đi thêm chuyến áp tải.

Trong khi đó, nhu cầu rút tiền biến động theo thứ trong tuần, theo ngày lương và theo mùa lễ. Ngân sách xuất quỹ và năng lực tổ áp tải lại có hạn. Đây là bài toán **ra quyết định dựa trên dự báo**, trong đó học máy cung cấp phần dự báo.

### 1.2 Phát biểu bài toán học máy theo (T, E, P)
| | Bài toán chính — dự báo nhu cầu | Bài toán phụ — cảnh báo ngày đột biến |
|---|---|---|
| **T** (nhiệm vụ) | Với mỗi ATM và mỗi ngày gốc $t_0$, dự báo nhu cầu rút tiền của 7 ngày tới ($h=1..7$), gồm giá trị điểm và các phân vị P50/P80/P90 | Phân lớp nhị phân: ngày mục tiêu có nhu cầu > 1.3 × mức thường lệ (trung bình 8 tuần cùng thứ) hay không |
| **E** (kinh nghiệm) | Lịch sử rút tiền theo ngày của 111 ATM (NN5, 1996–1998) cùng lịch lễ của Anh; khoảng 400 nghìn mẫu (ATM × ngày gốc × horizon) trong tập huấn luyện | Cùng các mẫu và đặc trưng, nhãn sinh tự động; tỷ lệ lớp dương khoảng 10% |
| **P** (thước đo) | WAPE (chính), MAE, RMSE, sMAPE; pinball loss và độ phủ cho phân vị; **chi phí vận hành và service level** khi dự báo được dùng để ra quyết định | PR-AUC, ROC-AUC, Precision/Recall/F1, Brier score; chi phí kỳ vọng khi bỏ sót và khi báo động giả |
| Loại | Học có giám sát — **hồi quy** | Học có giám sát — **phân lớp** |

Ngoài ra, đề tài dùng **học không giám sát** (K-Means) để gom các ATM có hành vi nhu cầu giống nhau.

### 1.3 Quy trình (pipeline)
```
NN5 (.ts) ─► điền khuyết chỉ bằng quá khứ ─► đặc trưng Direct (dữ liệu ≤ t0) ─► kiểm định chéo theo thời gian chọn siêu tham số
          ─► huấn luyện lại trên tập huấn luyện + xác thực ─► tập kiểm tra (12 ngày gốc) ─► dự báo cho 70 ngày holdout
          ─► phân bổ ngân sách (PuLP) / MILP rolling horizon ─► mô phỏng vận hành ─► chi phí, service level
```
**Tách huấn luyện và suy luận:** khi dự báo cho ngày gốc $t_0$, mô hình chỉ nhìn dữ liệu đến hết ngày $t_0$. Lịch của ngày mục tiêu được biết trước nên được dùng như đặc trưng. Mô hình không bao giờ được huấn luyện lại bằng dữ liệu của tập kiểm tra hay holdout trước khi các tập này được dùng để đánh giá.

### 1.4 Câu hỏi nghiên cứu
- **RQ1.** Yếu tố nào quyết định nhu cầu rút tiền theo ngày? Các mô hình học máy (của môn học và ngoài môn học) cải thiện độ chính xác so với baseline đến đâu?
- **RQ2.** Khi đưa dự báo có lượng hóa bất định vào bài toán tối ưu có ngân sách, sức chứa và lead time, chi phí vận hành thay đổi thế nào so với các chính sách truyền thống?
- **RQ3.** Chất lượng dự báo (WAPE) chuyển thành chất lượng quyết định (chi phí) như thế nào? Phần đóng góp của dự báo điểm và của mô hình bất định là bao nhiêu?

### 1.5 Đóng góp
1. Pipeline dự báo **Direct multi-horizon không rò rỉ**, có unit test cho từng bước, so sánh trong cùng một khung đánh giá:
   - toàn bộ các mô hình hồi quy của môn học: tuyến tính/Ridge, KNN, cây quyết định, Random Forest, SVR;
   - gradient boosting (XGBoost);
   - mô hình thống kê (SARIMA, ETS);
   - Deep Learning (LSTM, TCN).
2. Chọn mô hình bằng **kiểm định chéo theo thời gian** (time-series cross-validation), kèm chẩn đoán quá khớp (WAPE huấn luyện/CV/kiểm tra, đường cong xác thực, đường cong học), ablation đặc trưng và kiểm định thống kê có hiệu chỉnh đa so sánh.
3. Ba cách dự báo phân vị: quantile XGBoost, conformal, và Gaussian MLE (mô hình xác suất).
4. Bài toán phân lớp phụ dùng hồi quy logistic, Naive Bayes, SVM, cây quyết định và RF, với đầy đủ độ đo phân lớp và chọn ngưỡng theo chi phí.
5. Phần ra quyết định: phân bổ một kỳ, MILP rolling horizon và mô phỏng 70 ngày. Thí nghiệm RQ3 thiết kế 2×2 để tách phần đóng góp của dự báo điểm và của mô hình bất định.
6. Hai kiểm tra **khả năng tổng quát hóa**: dự báo cho ATM chưa có trong dữ liệu huấn luyện, và áp dụng quy trình lên một bộ dữ liệu độc lập (giao dịch tại các điểm đối tác gần ATM ở Nga, 2015).

### 1.6 Phạm vi
- **Trong phạm vi:** nhu cầu rút tiền theo ngày; thiếu tiền mặt tổng; một tổ áp tải với giới hạn giờ làm.
- **Ngoài phạm vi:** tối ưu lộ trình xe (VRP); cơ cấu mệnh giá; tiền nạp ngược vào máy; dữ liệu ngân hàng thật. Dữ liệu vận hành (sức chứa, chi phí) là **mô phỏng**.

---

## Chương 2. Cơ sở lý thuyết

Chương này tóm tắt các mô hình và phương pháp đánh giá mà đề tài sử dụng. Ký hiệu và cách trình bày theo bài giảng môn Học máy cùng giáo trình Bishop (PRML) và James và cộng sự (ISLR).

Mỗi mẫu huấn luyện là một bộ (ATM, ngày gốc $t_0$, horizon $h$):
- vector đặc trưng $\mathbf{x}\in\mathbb{R}^d$, chỉ dùng dữ liệu đến ngày $t_0$;
- nhãn là nhu cầu đã chuẩn hóa $y = Y_{t_0+h}/s_{t_0}$, trong đó $s_{t_0}$ là trung bình 28 ngày gần nhất của ATM.

### 2.1 Hồi quy tuyến tính, gradient descent và regularization (Slide 2)
Mô hình $\hat y=\theta_0+\boldsymbol\theta^\top\mathbf{x}$. Hàm mất mát bình phương sai số:

$$J(\boldsymbol\theta)=\frac{1}{2m}\sum_{i=1}^{m}\big(\hat y_i-y_i\big)^2 .$$

$J$ là hàm lồi nên có nghiệm đóng (phương trình chuẩn):

$$\hat{\boldsymbol\theta}=(X^\top X)^{-1}X^\top \mathbf{y}.$$

($X$ đã thêm cột 1 cho hệ số chặn.) Công thức chỉ dùng được khi $X^\top X$ khả nghịch. Khi đặc trưng đa cộng tuyến chính xác (ví dụ one-hot đủ mọi mức cùng hệ số chặn), $X^\top X$ suy biến; khi đó dùng giả nghịch đảo $X^{+}\mathbf y$ (nghiệm chuẩn nhỏ nhất). Với Ridge, $X^\top X+\lambda I$ luôn khả nghịch khi $\lambda>0$.

Gradient descent cập nhật **đồng thời** mọi tham số:

$$\boldsymbol\theta\leftarrow\boldsymbol\theta-\alpha\nabla J(\boldsymbol\theta),\qquad \nabla J=\tfrac1m X^\top(X\boldsymbol\theta-\mathbf{y}).$$

- $\alpha$ quá lớn thì thuật toán phân kỳ; $\alpha$ quá nhỏ thì hội tụ chậm (notebook 03c minh họa cả hai trường hợp).
- **Ridge** thêm phạt $\tfrac{\lambda}{2}\lVert\boldsymbol\theta\rVert^2$ lên các hệ số đặc trưng, làm co hệ số và giảm phương sai. **Hệ số chặn $\theta_0$ không bị phạt**: nếu phạt, dự báo sẽ phụ thuộc vào việc dịch gốc của $y$. Khi tâm hóa $X_c$ và $y$, nghiệm là $\hat{\boldsymbol\theta}=(X_c^\top X_c+\lambda I)^{-1}X_c^\top\mathbf y$ và $\hat\theta_0=\bar y-\hat{\boldsymbol\theta}^\top\bar{\mathbf x}$. `sklearn.linear_model.Ridge` (sau StandardScaler, `fit_intercept=True`) làm đúng như vậy, với `alpha` đóng vai $\lambda$.
- Ridge tương đương ước lượng **MAP** với prior Gaussian $\boldsymbol\theta\sim\mathcal N(0,\sigma^2/\lambda\,I)$ đặt lên các hệ số đặc trưng (không đặt lên $\theta_0$).
- Đặc trưng được chuẩn hóa (StandardScaler, fit trên tập huấn luyện) để GD hội tụ nhanh và phạt $\lambda$ công bằng giữa các đặc trưng.

### 2.2 K-láng giềng gần nhất — KNN (Slide 4)
Dự báo là trung bình (có trọng số theo nghịch đảo khoảng cách) nhãn của $k$ mẫu huấn luyện gần $\mathbf{x}$ nhất theo khoảng cách Euclid trên đặc trưng đã chuẩn hóa:

$$\hat y(\mathbf{x})=\frac{\sum_{i\in N_k(\mathbf{x})} w_i y_i}{\sum_{i\in N_k(\mathbf{x})} w_i}.$$

- $k$ nhỏ: phương sai cao (quá khớp). $k$ lớn: độ chệch cao (thiếu khớp). Đề tài chọn $k$ bằng đường cong xác thực (validation curve).
- Với trọng số nghịch đảo khoảng cách, một điểm huấn luyện có khoảng cách 0 tới chính nó nên sai số huấn luyện bằng 0, **trừ khi** có các điểm trùng đặc trưng nhưng khác nhãn: khi đó dự báo là trung bình nhãn của các điểm trùng và sai số huấn luyện dương.
- KNN không có pha học, nhưng chi phí dự báo tỉ lệ với $n$. Vì vậy đề tài huấn luyện trên mẫu con 60 000 dòng.

### 2.3 Cây quyết định, Random Forest, Gradient Boosting (Slide 6)
**Cây hồi quy (CART)** chia không gian đặc trưng theo các ngưỡng $x_j\le c$. Mỗi lần chia chọn cặp $(j,c)$ làm giảm nhiều nhất tổng bình phương sai số:

$$\min_{j,c}\Big[\sum_{x_i\in R_L}(y_i-\bar y_L)^2+\sum_{x_i\in R_R}(y_i-\bar y_R)^2\Big].$$

Giá trị dự báo là trung bình nhãn trong lá. Độ sâu tối đa và số mẫu tối thiểu ở lá kiểm soát độ phức tạp. Cây dễ giải thích nhưng **phương sai cao**.

**Random Forest** trung bình $B$ cây. Mỗi cây học trên một mẫu bootstrap (bagging), và mỗi lần chia chỉ xét một tập con ngẫu nhiên các đặc trưng (`max_features`), nhằm giảm tương quan giữa các cây:

$$\operatorname{Var}\big(\bar f\big)=\rho\sigma^2+\frac{1-\rho}{B}\sigma^2 .$$

Giảm $\rho$ và tăng $B$ làm giảm phương sai. Tăng $B$ không làm tăng độ chệch; giảm $\rho$ có thể làm độ chệch của từng cây tăng nhẹ.
- *Ghi chú:* lỗi OOB (out-of-bag) **không** dùng để chọn mô hình ở đây. Các mẫu của chuỗi thời gian phụ thuộc nhau, nên OOB đánh giá quá lạc quan. Đề tài dùng kiểm định chéo theo thời gian thay thế (mục 2.8).

**Gradient Boosting / XGBoost** cộng dồn các cây nhỏ $f_m$, mỗi cây khớp với gradient âm của hàm mất mát:

$$F_M(\mathbf{x})=\sum_{m=1}^{M}\eta f_m(\mathbf{x}),\qquad \mathcal L=\sum_i \ell(y_i,F(\mathbf{x}_i))+\sum_m\Big(\gamma T_m+\tfrac12\lambda\lVert w_m\rVert^2\Big).$$

- $\eta$ là learning rate, $T_m$ là số lá, $w_m$ là trọng số lá.
- Đề tài dùng $\ell=|y-\hat y|$ (**L1**, khớp với độ đo WAPE) cho dự báo điểm.
- Đề tài dùng **pinball loss** $\ell_q$ cho dự báo phân vị (mục 2.7).

### 2.4 Máy vector hỗ trợ — SVR và SVM (Slide 7)
**SVR** tìm hàm $f(\mathbf{x})=\mathbf{w}^\top\phi(\mathbf{x})+b$ phẳng nhất mà sai số không vượt $\varepsilon$, với biến chùng $\xi$:

$$\min\ \tfrac12\lVert\mathbf{w}\rVert^2+C\sum_i(\xi_i+\xi_i^*)\quad\text{s.t. } |y_i-f(\mathbf{x}_i)|\le\varepsilon+\xi_i^{(*)}.$$

- Kernel RBF $K(\mathbf{x},\mathbf{x}')=\exp(-\gamma\lVert\mathbf{x}-\mathbf{x}'\rVert^2)$ cho phép học quan hệ phi tuyến.
- $C$ cân bằng giữa độ phẳng của hàm và sai số. Đề tài chọn $C$ bằng đường cong xác thực.
- Huấn luyện có độ phức tạp khoảng $O(n^2)$ nên đề tài dùng mẫu con 15 000 dòng.

**SVM phân lớp** (bài toán phụ, mục 2.6) tối đa hóa lề giữa hai lớp. Điểm quyết định được chuyển thành xác suất bằng Platt scaling.

### 2.5 Mô hình xác suất (Slide 5)
Giả sử sai số chuẩn hóa của dự báo theo từng horizon $h$ phân phối $r_h\sim\mathcal N(\mu_h,\sigma_h^2)$. Hàm log-likelihood:

$$\ell(\mu,\sigma)=-\tfrac n2\log(2\pi\sigma^2)-\tfrac{1}{2\sigma^2}\sum_i(r_i-\mu)^2 ,$$

đạt cực đại tại $\hat\mu=\bar r$ và $\hat\sigma^2=\frac1n\sum(r_i-\bar r)^2$ (**MLE**). Phân vị mức $q$ của nhu cầu:

$$\hat y+s\,(\hat\mu_h+z_q\hat\sigma_h).$$

Mô hình này được so với phương pháp conformal (không giả định phân phối). Kiểm tra QQ-plot cho thấy sai số có **đuôi dày** hơn Gaussian (notebook 03c), giải thích vì sao conformal cho độ phủ tốt hơn.

**Gaussian Naive Bayes** (bài toán phụ) giả định các đặc trưng độc lập có điều kiện theo lớp, và mỗi đặc trưng phân phối Gaussian:

$$P(y\mid\mathbf{x})\propto P(y)\prod_j\mathcal N(x_j;\mu_{jy},\sigma^2_{jy}).$$

### 2.6 Hồi quy logistic và đánh giá phân lớp (Slide 3, Model-assessment)
$$P(y=1\mid\mathbf{x})=\sigma(\boldsymbol\theta^\top\mathbf{x})=\frac{1}{1+e^{-\boldsymbol\theta^\top\mathbf{x}}}.$$

Mô hình học bằng cách cực tiểu cross-entropy (tương đương MLE của phân phối Bernoulli). Khi thêm phạt L2 (mặc định của scikit-learn, dùng trong đề tài), ước lượng trở thành MAP với tiên nghiệm Gauss. Mỗi hệ số $\theta_j$ là log-odds, nên $e^{\theta_j}$ là **tỷ số odds** khi $x_j$ tăng một độ lệch chuẩn.

Với ngưỡng $\tau$:
- ma trận nhầm lẫn (TP, FP, FN, TN);
- $\text{Precision}=\frac{TP}{TP+FP}$, $\text{Recall}=\frac{TP}{TP+FN}$, $F_1=\frac{2PR}{P+R}$;
- ROC-AUC và PR-AUC đo khả năng xếp hạng (PR-AUC phù hợp hơn khi lớp dương hiếm);
- Brier score $\frac1n\sum(p_i-y_i)^2$ và đường calibration đo độ tin cậy của xác suất.

**Chọn ngưỡng theo chi phí.** Nếu bỏ sót (FN) tốn $c_{FN}$ và báo động giả (FP) tốn $c_{FP}$, ngưỡng Bayes là $\tau^*=c_{FP}/(c_{FP}+c_{FN})$. Đề tài chọn $\tau$ trên tập xác thực, rồi báo cáo trên tập kiểm tra **một lần duy nhất**.

### 2.7 Độ đo hồi quy và dự báo phân vị
Với nhu cầu thực $y_i$ và dự báo $\hat y_i$:
- $\text{MAE}=\frac1n\sum|y_i-\hat y_i|$
- $\text{RMSE}=\sqrt{\frac1n\sum(y_i-\hat y_i)^2}$
- $\text{WAPE}=\frac{\sum|y_i-\hat y_i|}{\sum|y_i|}$ — sai số tính trên tổng nhu cầu, không bị phóng đại khi $y_i$ nhỏ
- $\text{sMAPE}=\frac1n\sum\frac{2|y_i-\hat y_i|}{|y_i|+|\hat y_i|}$

**Pinball loss** cho phân vị $q$: $\ell_q(y,\hat y_q)=\max\{q(y-\hat y_q),(q-1)(y-\hat y_q)\}$. Hàm này đạt cực tiểu khi $\hat y_q$ đúng là phân vị $q$. Độ phủ thực tế (coverage) $\frac1n\sum\mathbb 1[y_i\le\hat y_{q,i}]$ nên xấp xỉ $q$.

**Conformal residual quantile**: lấy phân vị thực nghiệm của sai số out-of-sample (trên tập xác thực) cộng vào dự báo điểm. Phương pháp này không cần giả định phân phối. Lưu ý: với chuỗi thời gian, giả định *exchangeable* của conformal chỉ thỏa xấp xỉ, nên độ phủ được kiểm tra lại trên tập kiểm tra.

### 2.8 Đánh giá mô hình đáng tin cậy (Model-assessment)
- **Tách vai trò dữ liệu.** Tập huấn luyện dùng để học tham số. Tập xác thực (qua kiểm định chéo theo thời gian) dùng để chọn siêu tham số và ngưỡng. Tập kiểm tra chỉ dùng **một lần** để báo cáo. Holdout được giữ riêng cho mô phỏng vận hành.
- **Kiểm định chéo theo thời gian (time-series cross-validation, cửa sổ mở rộng).** K-fold và LOOCV không nhất thiết phải xáo trộn dữ liệu. Vấn đề là ở hầu hết các fold, tập huấn luyện chứa dữ liệu *sau* đoạn được đánh giá, nên mô hình được học bằng dữ liệu tương lai; với đặc trưng trễ, các mẫu kề nhau còn chia sẻ thông tin qua ranh giới fold. Bergmeir và Benítez [18] bàn về các điều kiện để k-fold vẫn dùng được với chuỗi thời gian; đề tài chọn cách an toàn hơn. Đề tài dùng 4 fold, mỗi fold 56 ngày. Với mỗi fold, mô hình chỉ học các mẫu có *ngày mục tiêu* trước fold.
- **Rò rỉ dữ liệu (leakage).** Mọi đặc trưng, bước điền khuyết, phép chuẩn hóa và phân cụm đều chỉ dùng dữ liệu $\le t_0$ hoặc dữ liệu của tập huấn luyện. Có unit test cho từng bước.
- **Bias–variance.**
  - *Đường cong xác thực (validation curve):* sai số huấn luyện và sai số CV theo độ phức tạp của mô hình.
  - *Learning curve:* sai số theo kích thước tập huấn luyện.
  - Khoảng cách lớn giữa train và CV là quá khớp; cả hai cùng cao là thiếu khớp.
- **Độ bất định và kiểm định.**
  - *Bootstrap ghép cặp:* lấy mẫu lại theo origin để có khoảng tin cậy của hiệu WAPE.
  - *Sign-flip test chính xác:* trên 12 ngày gốc, không cần giả định độc lập cùng phân phối.
  - *Diebold–Mariano:* chuỗi chênh lệch loss theo ngày, phương sai dài hạn Newey–West, hiệu chỉnh Harvey–Leybourne–Newbold.
  - *Holm–Bonferroni:* hiệu chỉnh khi làm nhiều phép so sánh trong cùng một họ.

### 2.9 Mô hình ngoài chương trình: LSTM và TCN
**LSTM** có cổng quên, cổng vào và cổng ra để điều khiển trạng thái nhớ $c_t$:

$$f_t=\sigma(W_f[h_{t-1},x_t]),\ i_t=\sigma(W_i[\cdot]),\ o_t=\sigma(W_o[\cdot]),\ c_t=f_t\odot c_{t-1}+i_t\odot\tanh(W_c[\cdot]),\ h_t=o_t\odot\tanh(c_t).$$

**TCN** dùng tích chập *nhân quả* (đầu ra tại $t$ chỉ phụ thuộc đầu vào $\le t$) với độ giãn (dilation) tăng dần $1,2,4,8,16$. Receptive field vì thế tăng theo cấp số nhân, và mạng huấn luyện song song được.

Cả hai mạng dự báo *phần hiệu chỉnh* trên nền mùa vụ (trung bình 4 tuần cùng thứ), học bằng L1 có mask, dừng sớm theo tập xác thực, và lấy trung bình 3 seed.

### 2.10 Tối ưu hóa tiếp quỹ (tóm tắt)
- **Điểm đặt hàng lại (ROP):** $\text{ROP}=\mu_{L+1}+z\sigma_{L+1}$ và nạp tiền lên mức $S\le K$.
- **MILP nhiều kỳ:** biến nhị phân $y_{it}$ cho biết có tiếp quỹ ATM $i$ ngày $t$ hay không; ràng buộc cân bằng tồn quỹ, sức chứa, ngân sách và năng lực tổ áp tải; giải lại mỗi ngày theo kiểu rolling horizon.
- Nhu cầu đưa vào là phân vị của **nhu cầu tích lũy**, tính từ các kịch bản sai số.

Chi tiết công thức nằm ở Phụ lục B.

---

### 2.11 Các nghiên cứu liên quan

| Công trình | Nội dung chính | Liên hệ với đề tài |
|---|---|---|
| Simutis và cộng sự (2007) [7] | Mạng neural dự báo nhu cầu theo ngày, sau đó tối ưu lượng nạp theo chi phí vốn, chi phí nạp và chi phí dịch vụ | Cùng khung "dự báo → tối ưu". Kết quả phụ thuộc tỷ lệ chi phí, vì vậy đề tài làm phân tích độ nhạy theo p/h và f |
| Žylius (2015) [8] | Phân tích các yếu tố của nhu cầu ATM: mùa vụ tuần, tháng, năm; ngày lễ; ngày lương | Cơ sở cho các nhóm đặc trưng lịch, ngày lương, lễ |
| Ben Taieb và cộng sự (2012) [6] | So sánh các chiến lược dự báo nhiều bước (Recursive, Direct, MIMO) trên chính bộ NN5 | Cơ sở để chọn chiến lược Direct |
| Bandara, Bergmeir, Smyl (2017) [9] | LSTM global trên NN5, có phân cụm chuỗi | Cơ sở cho LSTM global và cho đặc trưng cụm |
| Vangala & Ravi (2020) [10] | Dữ liệu ATM của một ngân hàng Ấn Độ: Random Forest cho sMAPE tốt nhất; LSTM và 1D-CNN không khác RF có ý nghĩa thống kê | Đề tài kiểm chứng lại câu hỏi "học sâu có hơn mô hình cây không" trên NN5, bằng cùng một khung kiểm tra và kiểm định |

**Khoảng trống đề tài nhắm tới.** Đa số công trình chỉ dừng ở độ chính xác dự báo, hoặc chỉ tối ưu với một dự báo cho trước. Rất ít công trình đo trực tiếp quan hệ **WAPE → tổng chi phí** dưới cùng một chính sách, khi ràng buộc ngân sách và thời gian giao được mô hình hóa tường minh. Đề tài đo quan hệ này trong thí nghiệm RQ3 (mục 6.4).

---

## Chương 3. Dữ liệu và phân tích khám phá

### 3.1 Bộ dữ liệu NN5

NN5 là bộ dữ liệu của cuộc thi dự báo NN5 (2008), gồm lượng tiền rút hằng ngày của 111 ATM tại Anh. Đề tài dùng bản **có giá trị khuyết** trong kho Monash [5] (định dạng `.tsf`).

**Bảng 3.1.** Thông số bộ dữ liệu (`m1_dataset_facts.csv`)

| Thuộc tính | Giá trị |
|---|---|
| Quy mô | 111 chuỗi × 791 ngày, từ 1996-03-19 đến 1998-05-18 (sau khi hiệu chỉnh lịch, mục 3.2) |
| Đơn vị | Không được công bố. Trung bình 18.45 mỗi ATM-ngày, lớn nhất 95.96 |
| Giá trị khuyết | 1.91% số ô; thêm 419 ô bằng 0 (nhiều khả năng ATM ngừng hoạt động) |
| Mức độ biến động | Hệ số biến thiên (CV) theo chuỗi từ 0.28 đến 0.60 |

**Xử lý giá trị khuyết không rò rỉ.** Bản "không khuyết" của NN5 điền ô trống bằng trung vị của mọi ngày cùng thứ **trong toàn bộ chuỗi**, tức là có dùng dữ liệu tương lai. Đề tài dùng bản có khuyết và tự điền như sau:
- Số 0 được coi là khuyết.
- Mỗi ô khuyết được điền bằng trung vị của tối đa 4 giá trị cùng thứ **trong quá khứ**.
- Tổng cộng 2 096 ô được điền. Một unit test kiểm tra rằng việc điền không dùng dữ liệu tương lai.

### 3.2 Giả thuyết hiệu chỉnh lịch +1 ngày

Khi đọc đúng nhãn ngày trong file `.tsf`, mẫu theo lịch không khớp với hành vi rút tiền ở Anh:
- Hai ngày thấp nhất mùa lễ là 24 và 25/12; ngày thấp ở dịp năm mới rơi vào 31/12 thay vì 1/1.
- Đỉnh tuần rơi vào thứ Năm, đáy rơi vào thứ Bảy.

Nếu dời mọi ngày thêm +1, các mẫu khớp với thực tế:
- Ngày thấp nhất rơi vào Giáng sinh, Boxing Day và 1/1.
- Đỉnh tuần rơi vào thứ Sáu (ngày lĩnh lương và chuẩn bị cuối tuần), đáy vào Chủ nhật.
- Các thứ Hai nghỉ lễ ngân hàng có nhu cầu thấp.

Không có siêu dữ liệu nào của NN5 xác nhận việc lệch ngày, nên đây là một **giả thuyết** dựa trên bằng chứng gián tiếp (mẫu lễ và mẫu tuần), không phải một sự thật đã kiểm chứng. Đề tài thêm tham số `data.date_offset_days: 1` và kiểm chứng bằng kiểm định chéo trên tập huấn luyện và tập xác thực, không dùng tập kiểm tra (Bảng 3.2). Dời lịch giảm WAPE CV từ 19.06% xuống 18.86%. Phần cải thiện lớn nhất nằm ở fold chứa Giáng sinh 1996, nơi các đặc trưng lễ có tác dụng: từ 31.96% xuống 31.00%.

**Bảng 3.2.** Kiểm chứng giả thuyết dời lịch, XGBoost, kiểm định chéo theo thời gian (`m3c_date_offset_check.csv`)

| Dời lịch | WAPE CV | Fold 1 (Giáng sinh 96) | Fold 2 | Fold 3 | Fold 4 |
|---|---|---|---|---|---|
| 0 ngày | 19.06 | 31.96 | 16.11 | 13.25 | 14.93 |
| +1 ngày | **18.86** | **31.00** | 15.93 | 13.26 | 15.25 |

### 3.3 Chia dữ liệu theo thời gian

Dữ liệu có thứ tự thời gian, nên không thể chia ngẫu nhiên. Nguyên tắc là **quá khứ để học, tương lai để đánh giá**. Bốn đoạn được cố định trước khi huấn luyện:

**Bảng 3.3.** Phân chia dữ liệu (`m1_splits.csv`)

| Tập | Khoảng thời gian | Số ngày | Vai trò |
|---|---|---|---|
| Tập huấn luyện | 1996-03-19 → 1997-10-20 | 581 | Học tham số; 3 fold đầu của kiểm định chéo |
| Tập xác thực | 1997-10-21 → 1997-12-15 | 56 | Fold 4 của kiểm định chéo; dừng sớm cho DL; hiệu chỉnh conformal; chọn ngưỡng phân lớp |
| Tập kiểm tra | 1997-12-16 → 1998-03-09 | 84 | Kiểm tra ngược với 12 ngày gốc theo tuần (và một bản với ngày gốc hằng ngày) |
| Tập mô phỏng (holdout) | 1998-03-10 → 1998-05-18 | 70 | Chỉ dùng cho mô phỏng vận hành |

Tập kiểm tra chứa mùa Giáng sinh 1997. Tập huấn luyện chỉ chứa **một** mùa Giáng sinh (1996). Đây là thách thức lớn nhất về khái quát hóa của bài toán.

### 3.4 Kết quả phân tích khám phá (trên tập huấn luyện và tập xác thực)

**Mùa vụ tuần rất mạnh.** Phân rã STL cho độ mạnh mùa vụ tuần 0.887 và độ mạnh xu hướng 0.397. So với mức trung bình (Bảng 3.4), thứ Sáu cao gấp 1.50 lần, thứ Bảy 1.30 lần, còn Chủ nhật thấp nhất (0.71 lần).

**Bảng 3.4.** Nhu cầu chuẩn hóa theo thứ trong tuần (`m1_day_of_week_profile.csv`)

| T2 | T3 | T4 | T5 | T6 | T7 | CN |
|---|---|---|---|---|---|---|
| 0.85 | 0.78 | 0.81 | 1.07 | **1.50** | 1.30 | 0.71 |

**Ngày trong tháng.** Cuối tháng cao hơn rõ rệt: ngày 27–30 khoảng 1.06–1.08 lần, ngày 31 là 1.19 lần, đúng với hiệu ứng ngày lương. Giữa tháng thấp nhất, ví dụ ngày 9 chỉ 0.91 lần.

**Ngày lễ.** Ngày nghỉ lễ ngân hàng có nhu cầu bằng 0.78 lần mức thường, còn 1–2 ngày trước lễ tăng lên 1.18 lần (người dân rút tiền trước kỳ nghỉ). Mùa Giáng sinh tạo cú sốc lớn nhất: nhu cầu tăng trước lễ rồi sụt mạnh trong các ngày lễ.

**Tương quan giữa các ATM.** Trung vị tương quan giữa các cặp ATM là 0.62 trên dữ liệu thô, nhưng chỉ còn 0.21 sau khi lấy sai phân bậc 7. Như vậy phần lớn tương quan đến từ **lịch chung**, không phải từ cú sốc chung. Điều này ủng hộ việc dùng một mô hình global cho cả 111 ATM, với lịch là đặc trưng.

![Hình 3.1](../../reports/figures/02_day_of_week.png)
**Hình 3.1.** Nhu cầu chuẩn hóa theo thứ trong tuần.

![Hình 3.2](../../reports/figures/06_stl_decomposition.png)
**Hình 3.2.** Phân rã STL của tổng nhu cầu mạng lưới: xu hướng, mùa vụ tuần, phần dư.

### 3.5 Từ phân tích khám phá đến đặc trưng

| Phát hiện | Đặc trưng tương ứng |
|---|---|
| Mùa vụ tuần mạnh | Độ trễ cùng thứ của ngày mục tiêu `sdw_1..8`, trung bình `sdw_mean_4/8`; thứ trong tuần |
| Hiệu ứng ngày lương | Ngày trong tháng, nhóm ngày trong tháng |
| Lễ và Giáng sinh | `is_holiday_gb`, `days_to/from_holiday`, `days_to/since_christmas` (lịch của ngày mục tiêu, biết trước) |
| Quy mô khác nhau giữa các ATM | Chuẩn hóa theo trung bình 28 ngày quá khứ $s_{i,t_0}$ |
| Hành vi khác nhau giữa các ATM | Cụm K-Means (one-hot) |

### 3.6 Mạng lưới mô phỏng

Chọn 20 ATM theo tứ phân vị của CV (tính trên tập huấn luyện), mỗi nhóm 5 ATM, seed 42. Cụm hành vi nhu cầu được tìm bằng K-Means trên hồ sơ thứ trong tuần, ngày trong tháng và CV. Đây là **cụm hành vi**, không phải loại vị trí thật của ATM.

---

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

---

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

---

## Chương 6. Từ dự báo đến quyết định

Chương này trả lời RQ2 và RQ3. Mô phỏng chạy trên 70 ngày holdout, dùng mạng lưới 20 ATM (Mục 4.8), và lặp lại với 5 seed cho dữ liệu vận hành. Hai chính sách ROP (P2, P3) dùng tham số đã tinh chỉnh trên giai đoạn kiểm tra (Mục 6.1); bản cấu hình mặc định (P2d, P3d) được giữ lại để đối chiếu. **Mọi chi phí trong chương này là chi phí mô phỏng**, đơn vị mVND (triệu VND mô phỏng).

### 6.1 Tinh chỉnh đường cơ sở trước khi so sánh

Một so sánh công bằng đòi hỏi đường cơ sở cũng được tinh chỉnh như chính sách đề xuất. Vì vậy, trước khi chạy trên holdout, nhóm chọn tham số cho cả ROP lẫn P4 trên **giai đoạn kiểm tra** (78 ngày, 16/12/1997–03/03/1998), dùng dự báo backtest lập hằng ngày. Holdout không được dùng ở bước này.

- **ROP (P2, P3):** quét $z=\Phi^{-1}(q)$ với $q\in\{0.2;\,0.3;\,\dots;\,0.9;\,0.95;\,0.98;\,0.99\}$ và số ngày phủ $c\in\{2,\dots,6\}$ ($c\le T-L=6$), kịch bản S1, 5 seed. Chọn cấu hình có tổng chi phí trung bình nhỏ nhất.

- **P4:** quét phân vị lập kế hoạch $q\in\{0.5;\,0.6;\,0.7;\,0.8;\,0.9;\,0.95\}$ trên cùng giai đoạn (S1, 2 seed trên Kaggle, sau đó kiểm tra lại với 5 seed), để kiểm tra giá trị $q=0.9$ đã đặt từ trước.

| **Chính sách** | **$z$ ($q$)** | **$c$ (ngày)** | **Chi phí** | **Phục vụ (%)** | **ATM-ngày thiếu** | **Nhàn rỗi TB** | **Chi phí mặc định** | **Giảm (%)** |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| P2 | $-0.25$ (0.4) | 6 | 1 405.3 | 96.95 | 60.2 | 9 003 | 1 531.0 | 8.2 |
| P3 | $-0.52$ (0.3) | 6 | 1 369.3 | 97.29 | 51.0 | 8 880 | 1 445.0 | 5.2 |

**Bảng 6.1.** Cấu hình ROP tốt nhất trên giai đoạn kiểm tra (S1, trung bình 5 seed). “Chi phí mặc định” là chi phí với $z=1.645$, $c=4$ trên cùng giai đoạn.

| $q$ | **Chi phí** | **Phục vụ (%)** | **ATM-ngày thiếu** | **Nhàn rỗi TB** | **Số lượt** |
|:--:|:--:|:--:|:--:|:--:|:--:|
| 0.5 | 1 424.3 | 97.69 | 126.5 | 5 510 | 509.5 |
| 0.6 | 1 357.6 | 98.18 | 104.5 | 5 734 | 510.5 |
| 0.7 | 1 320.9 | 98.34 | 84.5 | 5 956 | 502.0 |
| 0.8 | 1 273.8 | 98.70 | 63.5 | 6 163 | 503.5 |
| **0.9** | **1 254.1** | 98.92 | 42.0 | 6 761 | 505.5 |
| 0.95 | 1 267.3 | 98.93 | 32.5 | 7 410 | 508.5 |

**Bảng 6.2.** Kiểm tra phân vị lập kế hoạch $q$ của P4 trên giai đoạn kiểm tra (S1, trung bình 2 seed trên Kaggle).

**Bảng 6.2b.** Chạy lại với 5 seed như khi tinh chỉnh ROP, trên máy cá nhân (`m6_p4_q_5seeds.csv`).

| $q$ | Chi phí (TB ± độ lệch chuẩn) | Số seed tốt nhất |
|---|---|---|
| 0.5 | 1 423.2 ± 31.2 | 0/5 |
| 0.6 | 1 360.0 ± 36.0 | 0/5 |
| 0.7 | 1 315.4 ± 27.8 | 0/5 |
| 0.8 | 1 280.8 ± 26.4 | 0/5 |
| **0.9** | **1 239.3 ± 21.1** | **4/5** |
| 0.95 | 1 254.5 ± 38.5 | 1/5 |

Ba điểm đáng chú ý:

- Cả hai ROP đều chọn số ngày phủ lớn nhất ($c=6$) và hệ số an toàn *âm*. Nghĩa là ROP tốt nhất nạp thưa, mỗi lần nạp cho nhiều ngày, nhưng chấp nhận dự trữ thấp hơn trung bình. Với $f=2$ và $p/c_h\approx300$, bớt một lượt áp tải có lợi hơn giữ thêm dự trữ.

- Tinh chỉnh giảm chi phí của ROP trên giai đoạn này 8.2% (P2) và 5.2% (P3) so với cấu hình mặc định.

- Với P4, $q=0.9$ cho chi phí thấp nhất (1 254.1 với 2 seed). Chạy lại với 5 seed, $q=0.9$ vẫn rẻ nhất (1 239.3 ± 21.1) và tốt nhất ở 4/5 seed; $q=0.95$ tốt nhất ở seed còn lại nhưng trung bình đắt hơn 15.3 khi ghép cặp theo seed. Giá trị đặt từ trước vì vậy được giữ nguyên mà không cần nhìn holdout. Trên cùng giai đoạn, P4 rẻ hơn P3 đã tinh chỉnh 8.4% và P2 đã tinh chỉnh 10.8%. Đây là so sánh trên chính dữ liệu dùng để tinh chỉnh nên chỉ mang tính tham khảo. Kết quả trên holdout ở mục sau mới là kết quả chính.

### 6.2 RQ2: so sánh các chính sách tiếp quỹ

| **Kịch bản** | **P1** | **ROP mặc định** – **P2d** | **ROP mặc định** – **P3d** | **Đã tinh chỉnh / đề xuất** – **P2** | **Đã tinh chỉnh / đề xuất** – **P3** | **Đã tinh chỉnh / đề xuất** – **P4** | **P\* (tham chiếu)** |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| S1 – Bình thường | 1 601.6 | 1 152.1 | 1 099.4 | **990.1** | 994.7 | 1 014.1 | 895.5 |
| S2 – Nhu cầu +20% | 2 990.8 | 1 741.5 | 1 729.0 | 1 862.0 | 1 827.6 | **1 696.8** | 1 540.2 |
| S3 – Đột biến | 1 680.1 | 1 162.1 | 1 116.0 | 1 013.1 | **1 003.0** | 1 026.7 | 902.5 |
| S4 – Ngân sách −30% | 3 625.2 | 2 960.1 | 3 003.4 | 3 079.2 | 3 059.6 | **2 917.4** | 2 978.6 |
| S5 – Thời gian giao 2 ngày | 2 082.7 | 1 180.9 | 1 138.4 | 1 036.7 | **1 029.7** | 1 075.6 | 907.2 |
| S6 – Tối đa 5 lượt/ngày | 2 777.9 | 1 246.8 | 1 247.2 | 1 264.6 | 1 232.7 | **1 109.7** | 952.8 |

**Bảng 6.3.** Tổng chi phí mô phỏng trên 70 ngày holdout (mVND, trung bình 5 seed). Số in đậm là chi phí thấp nhất trong các chính sách khả thi (không tính P\*).

| **Kịch bản** | **Mức phục vụ (%)** – **P2** | **Mức phục vụ (%)** – **P3** | **Mức phục vụ (%)** – **P4** | **Chênh lệch chi phí của P4 so với** – **P2** | **Chênh lệch chi phí của P4 so với** – **P3** | **Chênh lệch chi phí của P4 so với** – **P2d** |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| S1 | 99.53 | 99.61 | 99.77 | +2.4 ± 1.1% | +2.0 ± 1.7% | −11.9 ± 2.2% |
| S2 | 94.20 | 94.45 | 95.63 | −8.8 ± 2.3% | −6.9 ± 6.0% | −2.4 ± 4.9% |
| S3 | 99.42 | 99.58 | 99.70 | +1.4 ± 1.4% | +2.4 ± 1.1% | −11.6 ± 2.7% |
| S4 | 81.59 | 81.71 | 82.82 | −5.3 ± 0.7% | −4.6 ± 0.5% | −1.4 ± 0.9% |
| S5 | 99.27 | 99.48 | 99.65 | +3.8 ± 2.1% | +4.5 ± 2.7% | −8.8 ± 2.6% |
| S6 | 96.27 | 96.55 | 97.57 | −12.0 ± 4.5% | −10.0 ± 2.2% | −10.9 ± 3.5% |

**Bảng 6.4.** Mức phục vụ và chênh lệch chi phí của P4, so theo cặp trên từng seed (trung bình ± độ lệch chuẩn). Giá trị âm: P4 rẻ hơn.

**Nhận xét chính** (Bảng 6.3, Bảng 6.4):

- **Khi tài nguyên dư (S1, S3, S5), ROP đã tinh chỉnh rẻ hơn P4 một chút**, khoảng 1.4–4.5%. Ở S1, P4 đắt hơn P2 2.4 ± 1.1%. Đổi lại, P4 có mức phục vụ cao hơn ở cả ba kịch bản và giữ ít tiền nhàn rỗi hơn P2 từ 12% đến 19% (S1: 7 292 so với 9 008 mVND).

- **Khi tài nguyên chung bị bó (S2, S4, S6), P4 rẻ nhất.** P4 rẻ hơn P2 đã tinh chỉnh 5.3–12.0% và rẻ hơn P3 đã tinh chỉnh 4.6–10.0%, đồng thời phục vụ tốt hơn (ví dụ S6: 97.57% so với 96.27%). Ở ba kịch bản này, ngân sách, số lượt áp tải hoặc lượng tiền phải chia cho các ATM trở thành nút thắt. ROP ra quyết định riêng cho từng ATM nên không phân bổ được tài nguyên chung, còn MILP thì có.

- **ROP tinh chỉnh không bền khi điều kiện thay đổi.** Tham số chọn ở điều kiện bình thường ($z$ âm) làm ROP thiếu dự trữ khi nhu cầu tăng: ở S2, P2 đã tinh chỉnh còn đắt hơn P2d 6.9% (1 862.0 so với 1 741.5) và phục vụ kém hơn (94.20% so với 95.29%). P4 giữ nguyên $q=0.9$ ở mọi kịch bản mà không gặp vấn đề này.

- **So với ROP mặc định, P4 rẻ hơn ở cả 6 kịch bản** (1.4–11.9% so với P2d). Tuy vậy, phần lớn mức chênh 11.9% ở S1 đến từ việc ROP mặc định chưa được tinh chỉnh: riêng việc tinh chỉnh đã giảm chi phí của P2 ở S1 14.1% (1 152.1 → 990.1) và của P3 9.5%.

- **Đóng góp của dự báo phụ thuộc tầng quyết định.** Với ROP mặc định, thay dự báo trung bình cùng thứ bằng XGBoost giảm chi phí 4.6% (P2d → P3d). Với ROP đã tinh chỉnh, hai dự báo cho chi phí gần như bằng nhau (990.1 so với 994.7). Trong khi đó, với cùng tầng MILP, XGBoost rẻ hơn dự báo trung bình cùng thứ 3.1% (1 006.0 so với 1 038.1, Bảng 6.9).

![Hình 6.1](../../reports/figures/m4_policy_comparison.png)
**Hình 6.1.** Chi phí và mức phục vụ của năm chính sách trong sáu kịch bản (trung bình 5 seed; P2, P3 là ROP đã tinh chỉnh).

#### Cơ cấu chi phí

| **Chính sách** | **Giữ tiền** | **Thiếu tiền** | **Cố định (lượt)** | **Tổng** | **Số lượt** | **ATM-ngày thiếu** | **Tiền nhàn rỗi TB** |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| P1 | 94.8 | 572.9 | 934.0 | 1 601.6 | 467.0 | 94.0 | 8 255 |
| P2d | 116.9 | 23.6 | 1 011.6 | 1 152.1 | 505.8 | 9.2 | 10 182 |
| P2 | 103.4 | 62.7 | 824.0 | 990.1 | 412.0 | 20.2 | 9 008 |
| P3 | 104.7 | 52.4 | 837.6 | 994.7 | 418.8 | 18.8 | 9 117 |
| **P4** | 83.7 | 30.8 | 899.6 | 1 014.1 | 449.8 | 15.4 | 7 292 |
| P\* | 60.2 | 5.7 | 829.6 | 895.5 | 414.8 | 8.8 | 5 240 |

**Bảng 6.5.** Cơ cấu chi phí ở kịch bản S1 (mVND, trung bình 5 seed).

Bảng 6.5 cho thấy P4 và ROP đã tinh chỉnh đi theo hai hướng khác nhau. So với P2, P4:

- **giữ ít tiền hơn:** tiền nhàn rỗi 7 292 so với 9 008 mVND (ít hơn 19%), chi phí giữ tiền thấp hơn 19.7 mVND;

- **thiếu tiền ít hơn:** 15.4 so với 20.2 ATM-ngày, chi phí thiếu tiền thấp hơn 31.9 mVND;

- **nhưng đi nhiều lượt hơn:** 449.8 so với 412.0 lượt, chi phí cố định cao hơn 75.6 mVND.

Chi phí cố định chiếm khoảng 89% tổng chi phí của P4, nên khoản tăng 75.6 mVND lớn hơn tổng hai khoản tiết kiệm (51.6 mVND), và P4 đắt hơn P2 khoảng 24 mVND. ROP đã tinh chỉnh chọn $c=6$ để nạp thưa nhất có thể. Một giả thuyết, chưa được kiểm chứng, là MILP cuốn chiếu tầm 7 ngày không gán giá trị cho tồn quỹ cuối tầm, nên ít khi nạp cho nhiều ngày như vậy.

So sánh P2d với P2 cho thấy tinh chỉnh ROP chủ yếu là **giảm số lượt** (505.8 → 412.0), chấp nhận thiếu tiền nhiều hơn (9.2 → 20.2 ATM-ngày). Chính sách P1 (chia đều ngân sách) cho thấy cái giá của việc *không* dùng dự báo: chi phí thiếu tiền lên tới 572.9 mVND.

![Hình 6.2](../../reports/figures/m4_daily_cash_S1.png)
**Hình 6.2.** Tồn quỹ toàn mạng lưới theo ngày của các chính sách ở kịch bản S1 (một seed).

#### P\* và chất lượng lời giải MILP

**P\* không phải cận dưới tuyệt đối.** Ở S4, P4 rẻ hơn P\* 2.05 ± 0.80%. Có hai lý do:

1.  P\* chỉ nhìn trước 7 ngày, nên vẫn là một chính sách cuốn chiếu chứ không phải tối ưu trên toàn bộ 70 ngày.

2.  Khi ngân sách bị siết, 78.3% số lần giải của P\* chạm giới hạn thời gian 3 giây, với gap trung bình 2.95% (Bảng 6.6).

Vì vậy P\* chỉ nên đọc là mức tham chiếu “dự báo hoàn hảo”, không phải tối ưu toàn cục.

| **Kịch bản** | **P4** – **Giây/lần** | **P4** – **% chạm giới hạn** | **P4** – **Gap (%)** | **P\*** – **Giây/lần** | **P\*** – **% chạm giới hạn** | **P\*** – **Gap (%)** |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| S1 | 1.67 | 16.0 | 0.95 | 1.37 | 9.7 | 0.76 |
| S2 | 2.93 | 88.0 | 5.27 | 2.86 | 84.0 | 3.85 |
| S3 | 1.68 | 16.6 | 1.12 | 1.33 | 6.6 | 0.74 |
| S4 | 2.61 | 58.0 | 2.49 | 2.87 | 78.3 | 2.95 |
| S5 | 1.60 | 17.7 | 1.16 | 1.26 | 9.9 | 0.80 |
| S6 | 2.58 | 62.6 | 5.94 | 1.55 | 18.6 | 1.47 |

**Bảng 6.6.** Thời gian giải MILP (HiGHS, giới hạn 3 giây, gap mục tiêu 2%) và tỷ lệ lần giải chạm giới hạn thời gian.

Ở các kịch bản bị bó (S2, S4, S6), bài toán khó hơn rõ rệt: phần lớn lần giải dừng ở giới hạn thời gian với gap 2.5–5.9%. Dù lời giải chưa tối ưu, đây lại chính là những kịch bản P4 có lợi thế lớn nhất so với ROP. Giới hạn thời gian giải cũng là lý do nhóm ghi nhận sai số mô phỏng khoảng $\pm1\%$ giữa các lần chạy.

### 6.3 Phân tích độ nhạy theo tham số chi phí

Các tham số chi phí do nhóm đặt, nên cần kiểm tra kết luận có phụ thuộc vào chúng hay không. Phân tích chạy trên lưới $p/c_h\in\{50.100.300.1000.3000\}$ $\times$ $f\in\{0.5;\,1;\,2;\,4;\,8\}$, ở kịch bản S1 với 1 seed. Ở **mỗi ô**, P2 được tinh chỉnh lại ($z$ và $c$) trên giai đoạn kiểm tra theo đúng quy trình ở Mục 6.1; P4 giữ $q=0.9$.

| $p/c_h$ / $f$ | **0.5** | **1** | **2** | **4** | **8** |
|:--:|:--:|:--:|:--:|:--:|:--:|
| 50 | 3.00 (16.68) | −0.96 (17.44) | 2.22 (22.40) | 12.49 (31.80) | 33.94 (49.03) |
| 100 | 3.21 (13.74) | 0.21 (13.69) | −2.21 (16.37) | 1.80 (22.18) | 12.58 (31.96) |
| **300** | 14.45 (12.90) | 9.44 (11.20) | **−0.96 (10.15)** | −7.35 (10.83) | −2.25 (17.65) |
| 1000 | 1.07 (8.61) | 4.19 (5.34) | 6.89 (6.89) | 5.44 (7.73) | −2.06 (9.17) |
| 3000 | −42.28 (−8.00) | −13.98 (2.47) | 3.94 (9.17) | 4.07 (2.84) | 5.72 (5.72) |

**Bảng 6.7.** Mức tiết kiệm (%) của P4 so với P2 đã tinh chỉnh lại theo từng ô; trong ngoặc là mức tiết kiệm so với P2d ($z=1.645$, $c=4$). S1, 1 seed. Ô in đậm là cấu hình mặc định; giá trị âm: P4 đắt hơn.

- So với ROP đã tinh chỉnh theo từng ô, P4 rẻ hơn ở **17/25 tổ hợp**. So với ROP mặc định, con số này là 24/25. Như vậy, nếu chỉ so với ROP mặc định, ta sẽ đánh giá quá cao lợi thế của P4.

- Lợi thế của P4 lớn nhất khi chi phí cố định cao và thiếu tiền tương đối rẻ ($p/c_h=50$, $f=8$: 33.9%). Khi đó, việc sắp xếp lượt áp tải cho cả mạng lưới quan trọng hơn dự trữ của từng ATM.

- P4 đắt hơn rõ khi thiếu tiền rất đắt và mỗi lượt áp tải rẻ ($p/c_h=3000$, $f\le1$: −42.3% và −14.0%). Ở các ô này, ROP tinh chỉnh chọn $z=2.33$ ($q=0.99$) và $c=2$, tức nạp thường xuyên với dự trữ cao, trong khi P4 vẫn giữ $q=0.9$. So sánh này vì vậy có lợi cho P2: P2 được tinh chỉnh ở từng ô, còn $q$ của P4 thì không.

- Ở hàng mặc định $p/c_h=300$, kết quả đổi chiều theo $f$ (từ −7.35% đến 14.45%), nhất quán với kết quả 5 seed ở S1 (P4 đắt hơn P2 2.4%).

- **Cảnh báo.** Với $p/c_h=50$ và $f=8$, mức phục vụ của P4 tụt còn 26.0%. Khi thiếu tiền gần như “miễn phí” so với một chuyến áp tải, tối ưu chi phí thuần túy sẽ chọn không phục vụ. Trong thực tế, cần thêm **ràng buộc mức phục vụ tối thiểu**, hoặc đặt $p$ phản ánh đúng chi phí uy tín của ngân hàng.

![Hình 6.3](../../reports/figures/m4_sensitivity_heatmaps.png)
**Hình 6.3.** Bản đồ nhiệt độ nhạy: chi phí P4, mức phục vụ P4 và mức tiết kiệm so với P2 đã tinh chỉnh lại theo từng ô ($p/c_h$, $f$).

#### Đánh đổi theo phân vị lập kế hoạch

| $q$ | **P4 (MILP)** – **Phục vụ (%)** | **P4 (MILP)** – **Nhàn rỗi** | **P4 (MILP)** – **Chi phí** | **P4 (MILP)** – **ATM-ngày thiếu** | **P3 (ROP, $c=6$)** – **Phục vụ (%)** | **P3 (ROP, $c=6$)** – **Nhàn rỗi** | **P3 (ROP, $c=6$)** – **Chi phí** |
|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 0.5 | 98.83 | 5 818 | 1 138.1 | 85.5 | 99.77 | 9 329 | 1 015.9 |
| 0.6 | 99.26 | 6 040 | 1 080.5 | 65.5 | 99.82 | 9 428 | 1 034.6 |
| 0.7 | 99.30 | 6 138 | 1 063.9 | 60.0 | 99.78 | 9 533 | 1 057.3 |
| 0.8 | 99.58 | 6 551 | 1 023.0 | 33.5 | 99.82 | 9 679 | 1 070.9 |
| **0.9** | 99.81 | 7 129 | **1 018.7** | 16.0 | 99.90 | 9 843 | 1 089.3 |
| 0.95 | 99.91 | 7 898 | 1 025.0 | 5.0 | 99.90 | 9 901 | 1 104.8 |

**Bảng 6.8.** Đánh đổi theo phân vị lập kế hoạch $q$ trên holdout (S1, trung bình 2 seed; tiền nhàn rỗi trung bình toàn mạng, mVND). P3 dùng $z=\Phi^{-1}(q)$ và số ngày phủ đã tinh chỉnh $c=6$.

Bảng 6.8 và Hình 6.4 (trái) chỉ mang tính minh họa, vì $q$ đã được chọn trên giai đoạn kiểm tra (Bảng 6.2):

- Với P4, tăng $q$ từ 0.5 lên 0.95 tạo ra một đường đánh đổi rõ ràng: mức phục vụ tăng từ 98.83% lên 99.91%, đổi lại tiền nhàn rỗi tăng từ 5 818 lên 7 898 mVND.

- Chi phí của P4 thấp nhất ở $q=0.9$ (1 018.7), trùng với giá trị chọn trên giai đoạn kiểm tra. Về lý thuyết, phân vị tối ưu của bài toán newsvendor là $p/(p+c_h)$, rất gần 1 khi $p/c_h\approx300$; nhưng chi phí cố định $f$ kéo phân vị tối ưu thực tế xuống thấp hơn.

- Với P3, chi phí tăng đều theo $q$ (1 015.9 ở $q=0.5$ lên 1 104.8 ở $q=0.95$) trong khi mức phục vụ gần như không đổi (99.77–99.90%). Điều này khớp với việc ROP tinh chỉnh chọn $q=0.3$.

- P4 ở $q=0.9$ và P3 ở $q=0.5$ có chi phí xấp xỉ nhau (1 018.7 so với 1 015.9) và mức phục vụ gần bằng nhau, nhưng P4 giữ ít tiền nhàn rỗi hơn khoảng 24% (7 129 so với 9 329 mVND).

### 6.4 Phân bổ ngân sách một kỳ

Bài toán phân bổ cho một ngày (ngày đầu holdout, nhu cầu lấy theo phân vị 0.9 của 3 ngày tới) được quét theo mức ngân sách $B$, tính theo tỷ lệ của ngân sách mặc định $B_0=4\,419$ mVND (bằng 1.25 lần nhu cầu trung bình mỗi ngày của mạng lưới trong giai đoạn huấn luyện):

- Khi $B=0$, không ATM nào được nạp và nhu cầu không đáp ứng kỳ vọng là 1 685.5 mVND.

- Khi $B$ bằng 25% $B_0$ (1 105 mVND), ngân sách là ràng buộc chặt: chỉ 5 ATM được nạp và nhu cầu không đáp ứng kỳ vọng còn 580.6 mVND. Giá trị biên của ngân sách, ước lượng bằng sai phân hữu hạn của giá trị tối ưu, là $-0.03$: mỗi mVND ngân sách thêm giảm hàm mục tiêu 0.03.

- Từ 50% $B_0$ (2 210 mVND) trở lên, ngân sách không còn chặt: cả 12 ATM cần nạp đều được nạp (tổng 1 685.5 mVND), và nhu cầu không đáp ứng kỳ vọng bằng 0.

Trong ngày đầu, tổng lượng cần nạp chỉ khoảng 38% $B_0$, nên ngân sách mặc định còn dư nhiều. Ở mô phỏng nhiều ngày, ngân sách của S4 ($0.7B_0\approx3\,093$ mVND) thấp hơn nhu cầu trung bình của giai đoạn holdout (3 806 mVND/ngày), nên ngân sách trở thành nút thắt và mức phục vụ của mọi chính sách giảm còn khoảng 82–83%. Đây cũng là kịch bản mà khả năng phân bổ ngân sách chung của MILP phát huy tác dụng (Mục 6.2).

### 6.5 RQ3: chất lượng dự báo chuyển thành chất lượng quyết định

#### Thiết kế thí nghiệm 2$\times$<!-- -->2

Giữ nguyên chính sách P4 và kịch bản S1 (5 seed, giới hạn giải 6 giây), chỉ thay **nguồn dự báo**. Mỗi nguồn được chạy theo hai cách:

- **Phần dư riêng (own):** kịch bản sai số được dựng từ phần dư của chính mô hình đó. Cách này phản ánh cả dự báo điểm lẫn mô hình bất định đi kèm.

- **Phần dư chung (shared):** mọi nguồn dùng chung phần dư của XGBoost. Cách này cô lập ảnh hưởng của **riêng dự báo điểm**.

| **Nguồn dự báo** | **WAPE holdout (%)** | **Phần dư riêng** – **Chi phí** | **Phần dư riêng** – **Phục vụ (%)** | **Phần dư riêng** – **ATM-ngày thiếu** | **Phần dư chung (XGBoost)** – **Chi phí** | **Phần dư chung (XGBoost)** – **ATM-ngày thiếu** |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| Dự báo hoàn hảo | 0.00 | 899.2 ± 17.8 | 99.96 | 9.4 | – | – |
| **XGBoost** | 16.14 | **1 006.0 ± 25.3** | 99.80 | 12.4 | 1 004.0 | 14.4 |
| Tổ hợp XGB + LSTM | 16.38 | 1 014.3 ± 29.6 | 99.77 | 14.4 | 1 010.8 | 15.8 |
| Random Forest | 16.51 | 1 013.8 ± 35.9 | 99.78 | 15.8 | 1 005.4 | 17.4 |
| TCN | 16.80 | 1 017.6 ± 20.4 | 99.82 | 13.8 | 1 010.8 | 14.4 |
| LSTM | 17.76 | 1 032.4 ± 18.2 | 99.76 | 14.8 | 1 011.7 | 21.6 |
| TB 8 tuần cùng thứ | 17.99 | 1 038.1 ± 27.1 | 99.87 | 7.0 | 1 033.9 | 33.4 |
| Ridge | 18.70 | 1 045.8 ± 22.1 | 99.83 | 10.6 | 1 045.2 | 29.0 |
| Seasonal Naive | 24.09 | 1 128.3 ± 27.2 | 99.29 | 25.8 | 1 118.0 | 41.0 |

**Bảng 6.9.** RQ3: tổng chi phí của P4 ở S1 theo nguồn dự báo (mVND, trung bình ± độ lệch chuẩn qua 5 seed). WAPE tính trên mạng lưới 20 ATM trong 70 ngày holdout.

![Hình 6.4](../../reports/figures/m4_tradeoff_rq3.png)
**Hình 6.4.** Trái: đánh đổi mức phục vụ và tiền nhàn rỗi theo phân vị $q$. Phải: WAPE trên holdout so với tổng chi phí của P4 cho từng nguồn dự báo.

#### Kết quả

1.  **Với phần dư riêng, chi phí tăng gần như đơn điệu theo WAPE.** Hệ số Spearman bằng 0.98 (cả khi tính và khi bỏ dự báo hoàn hảo), Pearson bằng 0.96 (Hình 6.4, phải). Cặp duy nhất đảo thứ tự là tổ hợp XGB + LSTM và Random Forest, chênh nhau 0.5 mVND, rất nhỏ so với độ lệch chuẩn giữa các seed.

    - Đổi từ Seasonal Naive sang XGBoost giảm chi phí 10.8%.

    - Đổi từ XGBoost sang dự báo hoàn hảo giảm thêm 10.6%. Đây là **giá trị còn lại của thông tin**: phần chi phí mà một dự báo tốt hơn vẫn còn có thể cắt giảm.

2.  **Dự báo điểm quan trọng khi khoảng cách chất lượng lớn.** Với phần dư chung, chênh lệch chi phí giữa Seasonal Naive và XGBoost vẫn là 114 mVND (10.2% chi phí của Naive), gần bằng mức 122 mVND (10.8%) ở thiết kế phần dư riêng. Hệ số Spearman giữa WAPE và chi phí ở thiết kế này là 0.93.

3.  **Giữa các mô hình tốt, khác biệt WAPE nhỏ không còn phân biệt được ở tầng quyết định.**

    - Năm mô hình XGBoost, tổ hợp, RF, TCN và LSTM có WAPE trong khoảng 16.1–17.8%.

    - Với phần dư chung, chi phí của chúng nằm trong khoảng 1 004.0–1 011.7, tức chênh nhau tối đa 7.7 mVND, nhỏ hơn độ lệch chuẩn giữa các seed của từng mô hình.

    - Riêng LSTM, chi phí giảm từ 1 032.4 xuống 1 011.7 khi chuyển sang phần dư chung. Như vậy phần chi phí thêm của LSTM ở thiết kế phần dư riêng chủ yếu đến từ **phân phối sai số** của nó, không phải từ dự báo điểm.

4.  **Mô hình bất định phải khớp với mô hình dự báo.**

    - Khi dự báo trung bình cùng thứ dùng phân phối sai số của XGBoost (hẹp hơn nhiều so với sai số thật của nó), số ATM-ngày thiếu tiền tăng từ 7.0 lên 33.4, và mức phục vụ giảm từ 99.87% xuống 99.53%.

    - Chi phí tổng lại *giảm* nhẹ (1 038.1 → 1 033.9), chỉ vì với $p/c_h\approx300$ thì thiếu tiền tương đối rẻ.

    - Đây là bằng chứng rằng **dải dự báo phải được hiệu chỉnh trên chính mô hình sinh ra nó**, đúng như lập luận của conformal ở Mục 5.7.

#### Trả lời RQ3

Chất lượng dự báo chuyển thành chất lượng quyết định theo hai tầng:

- Ở **khoảng cách lớn** (mô hình cơ sở so với học máy), dự báo điểm tốt hơn giảm chi phí đáng kể, khoảng 10–11%, và quan hệ gần như đơn điệu.

- Ở **khoảng cách nhỏ** (giữa các mô hình tốt, chênh nhau dưới 2 điểm WAPE), tầng quyết định không phân biệt được các dự báo điểm. Khi đó, độ chính xác của *phân phối sai số* quan trọng ngang hoặc hơn WAPE.

Giá trị của dự báo còn phụ thuộc tầng quyết định dùng nó: với MILP, XGBoost rẻ hơn dự báo trung bình cùng thứ 3.1%, nhưng với ROP đã tinh chỉnh thì hai dự báo cho chi phí gần như bằng nhau (Mục 6.2). Hệ quả thực tiễn: khi chọn mô hình cho hệ thống tiếp quỹ, không nên chỉ tối ưu WAPE. Cần đánh giá cùng lúc độ chính xác điểm và độ hiệu chỉnh của dải dự báo, rồi kiểm chứng bằng mô phỏng chi phí với chính sách sẽ dùng.

---

## Chương 7. Kết luận, hạn chế và hướng phát triển

### 7.1 Kết luận

1. **RQ1 — mô hình học máy.**
   - Trong cùng một khung đánh giá không rò rỉ, thứ tự các mô hình của môn học khớp với lý thuyết: tuyến tính (21.8%) < cây đơn, SVR, KNN (18.0–19.8%) < Random Forest (16.6%).
   - XGBoost với hàm mất mát L1 đạt WAPE 16.10%. Mức này giảm 44.50–47.52% theo tỷ lệ so với WAPE của mô hình cơ sở (29.01–30.68%), và tốt hơn có ý nghĩa thống kê (sau hiệu chỉnh Holm) so với mọi mô hình của học phần và các mô hình cơ sở; khác biệt với TCN và tổ hợp không có ý nghĩa.
   - Nhu cầu được quyết định bởi chu kỳ tuần, ngày lương và lịch lễ. Các ngày gần nhất gần như không thêm thông tin.
2. **RQ1 — học sâu.**
   - TCN đạt 18.01%, không khác XGBoost có ý nghĩa sau hiệu chỉnh. Trên 5 ngày gốc không chịu ảnh hưởng của Giáng sinh, TCN ngang XGBoost (14.02% so với 14.25%); góc nhìn này chỉ có tính tham khảo.
   - LSTM kém hơn rõ rệt, vì cửa sổ đầu vào chứa đoạn Giáng sinh bất thường.
   - Với dữ liệu nhỏ và sự kiện hiếm chỉ xuất hiện một lần, mô hình cây vẫn là lựa chọn thực dụng nhất.
3. **Đánh giá mô hình.**
   - Đường cong xác thực và đường cong học tái hiện đúng các dạng chưa khớp (Ridge, cây nông) và quá khớp (cây sâu, $C$ lớn ở SVR, $k$ nhỏ ở KNN).
   - Với dự báo phân vị, conformal cho độ phủ gần mức danh nghĩa nhất. Gaussian MLE cho dải quá rộng vì phần dư có đuôi dày.
4. **Phân lớp.**
   - Bài toán cảnh báo ngày đột biến minh họa nghịch lý accuracy (mô hình luôn đoán lớp đa số đạt 85.8% accuracy) và vai trò của PR-AUC. Xác suất được hiệu chỉnh tốt trên tập xác thực (ECE dưới 0.02) nhưng lệch khi tỷ lệ lớp dương tăng ở tập kiểm tra.
   - Random Forest đạt PR-AUC 0.654 và recall 0.725 ở ngưỡng chọn theo chi phí.
5. **RQ2 — vận hành (mô phỏng).**
   - Khi ROP được tinh chỉnh công bằng trên giai đoạn kiểm tra, P4 (XGBoost + kịch bản sai số + MILP cuốn chiếu) không còn rẻ nhất ở kịch bản cơ sở: ở S1, P4 đắt hơn ROP đã tinh chỉnh 2.4 ± 1.1%; ở S3, S5 đắt hơn 1.4–4.5%. Đổi lại, P4 phục vụ tốt hơn và giữ ít hơn 12–19% tiền nhàn rỗi.
   - P4 rẻ nhất khi tài nguyên chung bị bó (S2, S4, S6): thấp hơn ROP đã tinh chỉnh 5.3–12.0%. ROP tinh chỉnh ở điều kiện bình thường cũng kém bền khi nhu cầu tăng.
   - So với ROP mặc định ($z = 1.645$, $c = 4$), P4 rẻ hơn ở cả 6 kịch bản (11.9% ở S1), nhưng phần lớn mức chênh này đến từ việc ROP chưa được tinh chỉnh (riêng tinh chỉnh đã giảm chi phí ROP 14.1%).
   - Trong phân tích độ nhạy, P4 rẻ hơn ROP được tinh chỉnh lại theo từng ô ở 17/25 tổ hợp chi phí (24/25 nếu so với ROP mặc định).
6. **RQ3.**
   - Chi phí tăng gần như đơn điệu theo WAPE khi mỗi mô hình dùng phân phối sai số của chính nó (Spearman 0.98).
   - Thiết kế 2×2 cho thấy dự báo điểm quyết định chênh lệch lớn (Seasonal Naive so với XGBoost). Giữa các mô hình tốt, phân phối sai số quan trọng ngang WAPE.
7. **Khả năng tổng quát hóa** (notebook 05, chạy trên máy cá nhân).
   - Với ATM chưa có trong dữ liệu huấn luyện, WAPE chỉ tăng từ 16.22% lên 16.46% và vẫn thấp hơn mô hình cơ sở 12.55 điểm.
   - Trên chuỗi giao dịch tại điểm đối tác gần ATM ở Nga (2015, không phải lượng rút ATM), mô hình NN5 dùng thẳng không hơn mô hình cơ sở (51.25% so với 50.73%). Cùng quy trình huấn luyện và tinh chỉnh lại thì tốt hơn 2.78 điểm (47.95%), ngang Ridge.
   - Dải conformal phải hiệu chỉnh lại: P90 phủ 0.711 khi dùng nguyên bảng của NN5 và 0.897 sau khi hiệu chỉnh lại.

### 7.2 Giả định và hạn chế

- **Dữ liệu.** NN5 là dữ liệu ATM tại Anh giai đoạn 1996–1998, không đại diện cho Việt Nam. Kiểm tra trên chuỗi giao dịch đối tác ở Nga (mục 5.9) cho thấy quy trình dùng lại được nhưng trọng số đã học thì không; nhóm chưa có dữ liệu ATM của Việt Nam để kiểm tra trực tiếp. Đơn vị gốc không được công bố; số liệu được quy đổi bằng hệ số 10 thành "triệu VND mô phỏng". Lịch lễ dùng của Anh. Lịch được dời +1 ngày theo một giả thuyết dựa trên bằng chứng gián tiếp ở mục 3.2, không có siêu dữ liệu xác nhận.
- **Dữ liệu vận hành là mô phỏng.** Kết luận định lượng của RQ2 và RQ3 phụ thuộc các tham số trong `config/simulation.yaml` (xem phân tích độ nhạy).
- **Nhu cầu bị kiểm duyệt.** Dữ liệu chỉ ghi lượng rút thực tế; số 0 được coi là ATM ngừng hoạt động.
- **Sự kiện hiếm.** Tập huấn luyện chỉ có một mùa Giáng sinh. Tập kiểm tra chỉ có 12 ngày gốc theo tuần, nên khoảng tin cậy rộng.
- **Tinh chỉnh.** Lưới tìm kiếm còn nhỏ (12 cấu hình cho XGBoost). Giá trị $C$ tốt nhất của SVR nằm ở biên lưới. $k = 4$ của K-Means không phải giá trị tối ưu theo silhouette (dù WAPE CV với $k=3$ và $k=4$ chỉ chênh dưới 0.01 điểm). KNN và SVR được huấn luyện trên tập con. Tham số ROP ($z$, $c$) và phân vị $q$ của P4 được chọn trên giai đoạn kiểm tra, vốn chứa mùa Giáng sinh và biến động hơn holdout.
- **Tối ưu.** MILP bị giới hạn 3 giây mỗi lần giải, nên kết quả có thể lệch khoảng ±1% giữa các lần chạy. P* không phải cận dưới tuyệt đối. Trong phân tích độ nhạy, ROP được tinh chỉnh lại ở từng ô còn $q$ của P4 giữ cố định, nên so sánh hơi có lợi cho ROP. Phân tích độ nhạy dùng 1 seed và phân tích đánh đổi dùng 2 seed. Không xét lộ trình xe (VRP) và cơ cấu mệnh giá.

### 7.3 Hướng phát triển

- **Dự báo:**
  - Thêm biến sự kiện cho các mùa lễ chưa thấy.
  - Thử các mô hình nền tảng (foundation model) cho chuỗi thời gian (Chronos) và N-HiTS. Lưu ý: NN5 có thể đã nằm trong dữ liệu huấn luyện của Chronos.
  - Hiệu chỉnh conformal thích nghi theo thời gian.
- **Ra quyết định:**
  - Ràng buộc mức phục vụ tối thiểu (chance constraint).
  - Thêm giá trị tồn quỹ cuối tầm vào MILP để giảm số lượt áp tải, và tinh chỉnh $q$ theo từng cấu hình chi phí.
  - Tối ưu ngẫu nhiên hai giai đoạn dựa trên kịch bản.
  - Kết hợp với VRP và cơ cấu mệnh giá.
- **Áp dụng thực tế:** dùng dữ liệu ATM Việt Nam với lịch Tết âm lịch và chu kỳ lương. Mô hình phải được huấn luyện lại, tinh chỉnh lại và hiệu chỉnh lại dải dự báo trên dữ liệu trong nước (mục 5.9), tốt nhất với ít nhất một năm lịch sử.

---

## Tài liệu tham khảo

*Các mục [7]–[10] mới được đối chiếu ở mức tóm tắt (abstract). Nhóm cần đọc toàn văn trước khi trích dẫn số liệu cụ thể từ các bài này.*

[1] C. M. Bishop, *Pattern Recognition and Machine Learning*. Springer, 2006.
[2] G. James, D. Witten, T. Hastie, R. Tibshirani, *An Introduction to Statistical Learning*. Springer, 2013.
[3] K. P. Murphy, *Machine Learning: A Probabilistic Perspective*. MIT Press, 2012.
[4] Nguyễn Xuân Đức, *Bài giảng Học máy* (Slide 1–7, Đánh giá mô hình), Học viện Công nghệ Bưu chính Viễn thông.
[5] R. Godahewa, C. Bergmeir, G. I. Webb, R. J. Hyndman, P. Montero-Manso, "Monash Time Series Forecasting Archive", *NeurIPS Datasets and Benchmarks*, 2021. arXiv:2105.06643.
[6] S. Ben Taieb, G. Bontempi, A. F. Atiya, A. Sorjamaa, "A review and comparison of strategies for multi-step ahead time series forecasting based on the NN5 forecasting competition", *Expert Systems with Applications* 39(8):7067–7083, 2012.
[7] R. Simutis, D. Dilijonas, L. Bastina, J. Friman, "Optimization of cash management for ATM network", *Information Technology and Control* 36(1A), 2007.
[8] G. Žylius, "Evaluation of ATM cash demand process factors applied for forecasting with CI models", *Copernican Journal of Finance & Accounting* 4(2):211–235, 2015.
[9] K. Bandara, C. Bergmeir, S. Smyl, "Forecasting across time series databases using recurrent neural networks on groups of similar series: a clustering approach", arXiv:1710.03222, 2017.
[10] V. Vangala, V. Ravi, "ATM cash demand forecasting in an Indian bank with chaos and deep learning", arXiv:2008.10365, 2020.
[11] T. Chen, C. Guestrin, "XGBoost: A scalable tree boosting system", *KDD*, 2016.
[12] L. Breiman, "Random forests", *Machine Learning* 45:5–32, 2001.
[13] S. Hochreiter, J. Schmidhuber, "Long short-term memory", *Neural Computation* 9(8), 1997.
[14] S. Bai, J. Z. Kolter, V. Koltun, "An empirical evaluation of generic convolutional and recurrent networks for sequence modeling", arXiv:1803.01271, 2018.
[15] F. X. Diebold, R. S. Mariano, "Comparing predictive accuracy", *Journal of Business & Economic Statistics* 13(3), 1995.
[16] S. Holm, "A simple sequentially rejective multiple test procedure", *Scandinavian Journal of Statistics* 6(2), 1979.
[17] V. Vovk, A. Gammerman, G. Shafer, *Algorithmic Learning in a Random World*. Springer, 2005 (conformal prediction).
[18] C. Bergmeir, J. M. Benítez, "On the use of cross-validation for time series predictor evaluation", *Information Sciences* 191:192–213, 2012.
[19] A. Munirova (người tổ chức), "Tinkoff ATM Competition: Predict ATM cash flow", cuộc thi cộng đồng trên Kaggle, hạn nộp bài 09/12/2018. https://www.kaggle.com/competitions/tinkoffatm. Tệp dùng: `kaggle_partners_2015_2016.csv`, 782 731 byte, ngày tạo tệp trên Kaggle 01/12/2019, SHA-256 bắt đầu bằng `53772579bc8c4d65`; tải về ngày 31/10/2026, trang mô tả dữ liệu truy cập ngày 09/12/2026; sử dụng theo quy định của cuộc thi.

## Phụ lục A — Nhật ký quyết định và các mối đe dọa đến tính hợp lệ

Phần này liệt kê, một cách minh bạch, những quyết định thiết kế đã được đưa ra **sau khi** nhìn thấy kết quả trên backtest hoặc holdout:

| Quyết định | Đưa ra khi nào | Ảnh hưởng |
|---|---|---|
| Giả thuyết dời lịch NN5 +1 ngày | Sau khi một reviewer phát hiện mẫu lễ lệch ngày. Bằng chứng mô tả lấy từ train; kiểm chứng bằng CV trên train/validation (notebook 03c) | Chỉ ảnh hưởng các đặc trưng lễ; không dùng dữ liệu test |
| Hiệu chỉnh conformal bằng origin hằng ngày | Sau khi thấy độ phủ dao động theo horizon trên backtest | Thay đổi phương pháp, không chỉnh tham số theo test |
| `budget_ratio` = 1.25 | Sau lần chạy thử trên holdout (ở mức 1.0 mọi chính sách đều bị bó ngân sách). Nhu cầu ở validation và backtest cũng ủng hộ mức này | Có thể làm lợi thế tương đối của P4 lạc quan hơn một chút |
| Dùng XGBoost cho P4 | Sau backtest | Backtest là tập test của mô hình dự báo, nhưng là tập "chọn" của phần ra quyết định. Holdout vẫn chưa được dùng |
| Loss L1 cho XGBoost | Sau reviewer (để so sánh công bằng với DL) | Áp dụng như nhau cho mọi lần chạy lại |
| Tinh chỉnh bằng kiểm định chéo 4 fold thay cho một tập xác thực | Sau reviewer (bám sát bài giảng Đánh giá mô hình) | Chỉ dùng tập huấn luyện và tập xác thực; tập kiểm tra vẫn chỉ dùng để báo cáo |
| Giữ $k = 4$ cho K-Means | Trước khi tính silhouette (silhouette tốt nhất ở $k = 3$) | Không đổi kết quả: WAPE CV 18.78 / 18.77 / 18.78% với $k=3$ / $k=4$ / không dùng cụm (notebook 06) |
| Residual dạng cộng, chuẩn hóa theo mức nền của ATM | Sau khi thấy residual tương đối "nổ" ở ngày nhu cầu thấp | Áp dụng cho mọi nguồn dự báo trong RQ3 |
| Phân vị lập kế hoạch $q = 0.9$ cho P4 | Đặt từ trước; phiên bản đầu chỉ kiểm tra bằng phép quét trên holdout. Sau phản biện, $q$ được kiểm tra lại trên giai đoạn kiểm tra (Bảng 6.2) và $q = 0.9$ vẫn tốt nhất | Holdout không còn dùng để chọn $q$ |
| Tinh chỉnh ROP ($z$, $c$) trên giai đoạn kiểm tra | Sau khi phản biện chỉ ra ROP dùng $z = 1.645$ chưa tinh chỉnh; khi đó nhóm đã thấy kết quả holdout của phiên bản đầu | Kết luận RQ2 đổi chiều ở S1, S3, S5. Bản mặc định được giữ lại (P2d, P3d) để đối chiếu |
| Kiểm tra tổng quát hóa (notebook 05) | Sau phản biện "chưa chứng minh được khả năng tổng quát hóa"; đã biết mọi kết quả NN5 | Không đổi kết quả nào trước đó; siêu tham số trên dữ liệu Nga được chọn bằng 28 ngày xác thực, không dùng 84 ngày kiểm tra |
| Kiểm tra bổ sung (notebook 06) | Sau phản biện lần hai; đã biết mọi kết quả | Không đổi số liệu đã báo cáo; chỉ thêm chẩn đoán (môi trường, $k$, hiệu chỉnh xác suất, chi phí tính toán, $q$ với 5 seed) |
| Góc nhìn "ngày gốc sạch" (từ 1998-02-01) | Đặt ra sau khi xem WAPE theo từng ngày gốc trên tập kiểm tra | Chỉ để mô tả, không dùng chọn mô hình; 5 ngày gốc, không kiểm định |

**Các mối đe dọa khác:**
- Chỉ có 12 ngày gốc theo tuần trong tập kiểm tra.
- Mùa Giáng sinh chỉ xuất hiện một lần trong tập huấn luyện.
- MILP bị giới hạn thời gian giải nên kết quả mô phỏng lệch khoảng ±1% giữa các lần chạy.
- Tham số ROP và phân vị $q$ của P4 được chọn trên giai đoạn kiểm tra (chứa mùa Giáng sinh). Trên chính giai đoạn này, P4 rẻ hơn ROP đã tinh chỉnh khoảng 8–11%, nhưng trên holdout thì đắt hơn ở S1, S3, S5.
- Trong phân tích độ nhạy, ROP được tinh chỉnh lại ở từng ô chi phí, còn $q$ của P4 giữ nguyên 0.9; so sánh này hơi có lợi cho ROP.
- Phần dư và dự báo backtest trên tập kiểm tra được dùng lại để dựng kịch bản sai số và để tinh chỉnh tham số chính sách; không ảnh hưởng số liệu độ chính xác dự báo.
- Chi phí vận hành là tham số mô phỏng.
- Dữ liệu là của Anh giai đoạn 1996–1998.
- Kiểm tra trên dữ liệu Nga (mục 5.9) chỉ có 49 ATM, 177 ngày huấn luyện và một giai đoạn kiểm tra không có ngày lễ, nên chưa nói được gì về mùa lễ ở một quốc gia khác. Đây là giao dịch tại điểm đối tác gần ATM chứ không phải lượng rút ATM, và phép biến đổi giá trị không được công bố [19].

## Phụ lục B — Tái lập kết quả

- **Thứ tự chạy trên Kaggle:**
  1. `01 → 02 → 03 → 03d`
  2. `03b` (GPU), `03c`, `04a`
  3. `04b`
  4. `05` chạy trên máy cá nhân, sau `03` (đọc `m3_xgb_tuning.csv`); cần thêm tệp `kaggle_partners_2015_2016.csv` [19].
  5. `06` chạy trên máy cá nhân, sau `03`, `03b`, `03d` và `04a`; đọc lại kết quả Kaggle và ghi các bảng `m6_*.csv`.

  Có thể dùng `python scripts/kaggle_push.py all`.
- **Seed:** 42. Có 43 unit test (`pytest tests`), kiểm tra rò rỉ dữ liệu, điền khuyết, ràng buộc phân bổ, bất biến mô phỏng, độ đo và kiểm định.
- **Bảng số liệu:** `reports/tables/`. Bảng tổng hợp: `docs/KetQua_Kaggle.md`, sinh bằng `scripts/make_results_md.py`.
