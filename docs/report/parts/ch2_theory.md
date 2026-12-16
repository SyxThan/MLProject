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
