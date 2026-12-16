# Kế hoạch cải thiện BTL (tổng hợp từ 4 bản review R1–R4)

Bốn bản review đặt ở `docs/review/`:
- R1: đối chiếu với môn học
- R2: phương pháp ML
- R3: báo cáo và slide
- R4: code

Cả 4 bản **không tìm thấy leakage hay bug nghiêm trọng**, và mọi con số tính lại đều khớp với artifact. Những điểm yếu chính được gom thành 4 nhóm dưới đây. Các mục đánh dấu ✅ là mục sẽ làm trong đợt này.

## A. Dữ liệu
- ✅ **Lịch lệch 1 ngày** (R2-A1, đã kiểm chứng trên dữ liệu). Nếu dùng đúng nhãn ngày trong file:
  - Hai ngày thấp nhất mùa lễ là 24 và 25/12; ngày thấp ở dịp năm mới rơi vào 31/12 thay vì 1/1.
  - Đỉnh tuần rơi vào thứ Năm, đáy rơi vào thứ Bảy.

  Nếu dời mọi ngày +1, các mẫu trên khớp với hành vi thực tế ở Anh:
  - thấp nhất vào Giáng sinh, Boxing Day và ngày 1/1;
  - đỉnh tuần vào thứ Sáu, đáy vào Chủ nhật;
  - các thứ Hai nghỉ lễ ngân hàng cũng có nhu cầu thấp, đúng như kỳ vọng.

  → Thêm tham số `data.date_offset_days: 1`, so sánh hai phương án trên tập validation, và ghi rõ bằng chứng vào báo cáo.

## B. Kiến thức môn học (R1)
- ✅ **Thêm các mô hình hồi quy của môn vào cùng một backtest:**
  - KNN (Slide4)
  - Cây quyết định đơn (Slide6)
  - SVR (Slide7)
  - Hồi quy tuyến tính OLS, và một bản gradient descent tự cài để so với nghiệm đóng (Slide2)
- ✅ **Mô hình xác suất (Slide5):** giả định phần dư theo phân phối Gaussian, ước lượng tham số bằng MLE theo từng horizon, rồi suy ra phân vị. So sánh với conformal.
- ✅ **Bài toán phân lớp phụ "ngày nhu cầu đột biến"** (Slide3, Slide5, Slide7 và nửa phân lớp của bài Model-assessment):
  - Mô hình chính là logistic regression; đối chiếu với Gaussian Naive Bayes, SVM, cây quyết định và RF.
  - Đánh giá bằng ma trận nhầm lẫn, Precision/Recall/F1, ROC-AUC, PR-AUC, Brier score và calibration.
  - Ngưỡng phân lớp được chọn trên tập validation theo chi phí.
- ✅ **Đánh giá mô hình theo đúng tinh thần môn học:**
  - Cross-validation theo thời gian (expanding window, 4 fold, có một fold chứa Giáng sinh 1996) để chọn siêu tham số.
  - Bảng WAPE trên tập train / validation / test để chẩn đoán quá khớp.
  - Learning curve theo kích thước tập train, và validation curve theo siêu tham số (k của KNN, độ sâu cây, alpha của Ridge, C của SVR, số cây).
  - Thảo luận bias–variance dựa trên các đường cong trên.
- ✅ **K-Means:** dùng elbow và silhouette để chọn k. Feature `cluster` được one-hot thay vì đưa vào như số thứ tự.

## C. Phương pháp (R2, R4)
- ✅ **XGBoost dùng loss L1** (`reg:absoluteerror`) cho khớp với WAPE và với mạng DL. Đây là lý do khẳng định "TCN tốt nhất" bị lệch.
- ✅ **Ablation nhóm feature** bằng cách train lại: bỏ Giáng sinh, bỏ lag gần, bỏ lag cùng thứ, bỏ rolling. Cách này thay cho kết luận chỉ dựa trên SHAP; feature `sdw_1` trùng hẳn với `lag_o{7−h}`.
- ✅ **Kiểm định thống kê:**
  - Thêm sign-flip test chính xác trên 12 origin.
  - Hiệu chỉnh Holm cho từng họ kiểm định.
  - Sửa phương sai DM (chia cho T, đảm bảo luôn ≥ 0).
  - p-value bootstrap dùng hiệu chỉnh +1 và chỉ so trên các dòng chung của hai mô hình.
  - Thêm test cho `metrics.py`.
- ✅ **Deep learning:**
  - Khi refit, phát lại đúng lịch learning rate của lần chạy có early stopping.
  - Viết lại phần phân tích lỗi: lệch pha ở h=7 với origin hằng ngày, và cửa sổ input sau Giáng sinh làm hỏng LSTM.
  - Thêm view "origin sạch".
- ✅ **RQ3 thiết kế lại để tách hai yếu tố:**
  - Residual chuyển sang dạng cộng, chuẩn hóa theo mức nền của ATM (không còn residual tương đối bị nổ).
  - Thiết kế 2×2: mỗi nguồn dự báo dùng residual của chính nó, hoặc dùng chung một bộ residual.
  - Tăng lên 5 seed và nâng time limit của MILP.
- ✅ **Tái lập:** pin phiên bản thư viện, thêm `torch` và `scipy` vào requirements, cho chế độ `ATM_SMOKE` ghi output vào thư mục riêng, và ghi lại mỗi lần solver phải dùng phương án dự phòng.

## D. Báo cáo và slide (R3)
- ✅ Phát biểu bài toán theo (T, E, P); viết mục cơ sở lý thuyết có công thức cho từng mô hình của môn; thêm tài liệu tham khảo; chèn hình kèm đánh số; thống nhất thuật ngữ.
- ✅ Sửa khoảng 10 chỗ lệch số liệu; bỏ các placeholder; sửa mâu thuẫn "DL nằm ngoài phạm vi".
- ✅ Cân lại trọng tâm: khoảng 70% ML, 25% tối ưu, 5% demo. Đổi câu chuyện thành "rẻ hơn với service level tương đương".
- ✅ Dàn ý slide mới và bộ câu hỏi bảo vệ (lấy từ R3).
- ✅ Mục "Nhật ký quyết định / Threats to validity": ghi rõ những quyết định đã được đưa ra sau khi xem kết quả backtest hoặc holdout.

## Ngoài phạm vi môn học (làm nếu còn thời gian)
- Chronos-Bolt zero-shot (foundation model) và N-HiTS. Lưu ý: NN5 có thể đã nằm trong dữ liệu huấn luyện của Chronos.
