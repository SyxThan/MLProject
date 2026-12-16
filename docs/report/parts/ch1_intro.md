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
