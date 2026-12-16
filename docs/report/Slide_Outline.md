# Dàn ý slide bảo vệ (16 slide chính, khoảng 17 phút, cộng 2 phút demo)

Tiêu đề mỗi slide được viết dưới dạng **kết luận**. Mọi số liệu lấy từ `docs/KetQua_Kaggle.md`. Phân bổ nội dung: khoảng 70% học máy, 25% ra quyết định, 5% demo.

| # | Tiêu đề (dạng kết luận) | Nội dung / hình | Thời gian |
|---|---|---|---|
| 1 | Dự báo tốt hơn giúp tiếp quỹ ATM rẻ hơn 9–13% với mức phục vụ tương đương | Tên đề tài, nhóm; một câu kết quả; sơ đồ 4 bước dự báo → phân bổ → tiếp quỹ → chi phí | 0:30 |
| 2 | Bài toán học: hồi quy nhu cầu 7 ngày tới cho 111 ATM, kèm một bài toán phân lớp phụ | Bảng **T-E-P** cho hồi quy và phân lớp; học có giám sát, cùng K-Means (không giám sát); RQ1–RQ3 | 1:00 |
| 3 | NN5: 111 ATM × 791 ngày; tự điền khuyết chỉ bằng quá khứ; lịch phải dời +1 ngày | Bảng 3.1; bằng chứng dời lịch (Giáng sinh, đỉnh thứ Sáu) và CV 19.06 → 18.86; sơ đồ 4 tập | 1:00 |
| 4 | Nhu cầu do lịch quyết định: thứ Sáu 1.5×, cuối tháng 1.2×, Giáng sinh là cú sốc lớn nhất | `02_day_of_week`, `06_stl`; bảng "từ EDA → đặc trưng" | 1:00 |
| 5 | Một mô hình global, chiến lược Direct, mọi đặc trưng lấy từ dữ liệu ≤ t₀ | Sơ đồ tạo mẫu (t₀, độ trễ cùng thứ, ngày mục tiêu); chuẩn hóa theo trung bình 28 ngày; 3 unit test chống rò rỉ | 1:00 |
| 6 | So sánh toàn bộ mô hình hồi quy của môn, cộng boosting, thống kê và DL, trên cùng một khung | Bảng 4.2: mỗi mô hình một dòng trực giác và một công thức (OLS/Ridge, KNN, CART/RF, SVR, XGBoost, LSTM/TCN) | 1:15 |
| 7 | Chọn siêu tham số bằng kiểm định chéo theo thời gian, không dùng K-fold | 4 fold cửa sổ mở rộng (fold 1 có Giáng sinh); vì sao K-fold gây rò rỉ; tập kiểm tra chỉ dùng một lần | 1:00 |
| 8 | Đường cong xác thực cho thấy đúng đánh đổi bias–variance | `m3_validation_curves` (cây: chữ U; KNN: k = 40; SVR: C nhỏ; Ridge phẳng); bảng huấn luyện / CV / kiểm tra; lưu ý sai số huấn luyện của KNN bằng 0 | 1:15 |
| 9 | Phương pháp tổ hợp thắng: XGBoost 16.1% so với 30.7% của Naive, tốt hơn mọi mô hình sau Holm | Bảng 5.2 (cột WAPE); bảng kiểm định 5.3 (CI, sign-flip, DM, Holm); RF chỉ kém 0.5 điểm | 1:30 |
| 10 | Chu kỳ tuần, ngày lương và lịch lễ quyết định nhu cầu; các ngày gần nhất gần như vô ích | SHAP theo nhóm và ablation (Bảng 5.5); SHAP khác ablation khi đặc trưng tương quan; mã ATM gây quá khớp | 1:00 |
| 11 | DL: TCN ngang XGBoost ở điều kiện bình thường, nhưng thua ở Giáng sinh, sự kiện chỉ thấy một lần | `m3b_dl_vs_ml` (phải); ngày gốc 12-22: 41% so với 27%; LSTM sau Giáng sinh 24–25%; ngày gốc sạch: TCN 14.02% tốt nhất | 1:15 |
| 12 | Conformal cho độ phủ gần đúng; Gaussian MLE quá rộng vì đuôi dày | Bảng 5.7; độ nhọn dư 6.6; `m3_quantile_band` | 1:00 |
| 13 | Phân lớp ngày đột biến: accuracy đánh lừa, phải nhìn PR-AUC | Mô hình luôn đoán lớp đa số đạt 85.8% accuracy với recall 0; RF PR-AUC 0.654; ngưỡng theo chi phí ≈ ngưỡng Bayes 0.167; `m3d_roc_pr_calibration` | 1:15 |
| 14 | Từ dự báo đến quyết định: kịch bản sai số → phân vị nhu cầu tích lũy → MILP cuốn chiếu | Sơ đồ; 5 chính sách, 6 kịch bản, 70 ngày × 5 seed; **dữ liệu vận hành là mô phỏng** | 1:00 |
| 15 | P4 rẻ nhất ở 6/6 kịch bản; chi phí tăng đơn điệu theo WAPE | `m4_policy_comparison`; S1: −13.1% so với P2, −8.9% so với P3, mức phục vụ 99.83 so với 99.82; RQ3 2×2 (`m4_tradeoff_rq3`, phải); cảnh báo p/h | 1:30 |
| 16 | Kết luận, hạn chế, hướng phát triển | 3 kết luận học máy và 1 kết luận vận hành; dữ liệu Anh, chi phí mô phỏng, chỉ một mùa Giáng sinh; chance constraint, dữ liệu Việt Nam | 1:00 |
| 17 | Demo dashboard | Video quay sẵn 60–90 giây (dự phòng khi Streamlit lỗi) | 2:00 |

**Slide dự phòng (không trình chiếu, mở khi được hỏi):**
- công thức MILP; HiGHS so với CBC;
- độ nhạy p/h × f; đánh đổi theo q; P* ở S4;
- bảng tinh chỉnh XGBoost/RF; learning curve; gradient descent (3 tốc độ học);
- K-Means: elbow và silhouette;
- SHAP beeswarm; tỷ số odds của hồi quy logistic; ma trận nhầm lẫn;
- MAE/RMSE đầy đủ.

**Phân vai gợi ý:** người 1 (slide 1–4), người 2 (slide 5–9), người 3 (slide 10–13), người 4 (slide 14–17).

---

# Bộ câu hỏi bảo vệ (Q&A)

| # | Câu hỏi | Trả lời gợi ý (số liệu từ lần chạy Kaggle) |
|---|---|---|
| Q1 | Phát biểu bài toán theo (T, E, P)? Có giám sát hay không giám sát? | **T:** hồi quy nhu cầu h = 1..7 ngày cho từng ATM. **E:** lịch sử 111 ATM × 791 ngày cùng lịch lễ Anh, khoảng 393 nghìn mẫu huấn luyện. **P:** WAPE (chính), MAE, RMSE, mất mát phân vị, và chi phí ở tầng quyết định. Đây là học có giám sát. Bài toán phân lớp đột biến cũng có giám sát. K-Means là phần không giám sát. |
| Q2 | Vì sao không dùng K-fold? | Dữ liệu có thứ tự thời gian; K-fold sẽ dùng tương lai để dự báo quá khứ. Nhóm dùng kiểm định chéo cửa sổ mở rộng với 4 fold 56 ngày; fold 1 chứa Giáng sinh 1996 và fold 4 là tập xác thực. Tập kiểm tra (84 ngày) chỉ dùng một lần để báo cáo; tập holdout (70 ngày) chỉ dùng cho mô phỏng. |
| Q3 | Làm sao chắc chắn không rò rỉ? | (i) Không dùng bản NN5 "không khuyết" vì bản này điền bằng trung vị của cả chuỗi. Nhóm tự điền 2 096 ô bằng trung vị cùng thứ trong quá khứ. (ii) Mọi đặc trưng có ngày ≤ t₀. (iii) Unit test: đặt y[t] = t; thay dữ liệu sau t₀ rồi kiểm tra đặc trưng không đổi; có test tương tự cho cửa sổ DL. Tổng cộng 40 test đều đạt. |
| Q4 | Vì sao dùng WAPE? | MAPE bùng nổ khi y gần 0 (có 419 ô bằng 0). WAPE = Σ\|e\|/Σ\|y\| có trọng số theo khối lượng tiền, gắn trực tiếp với chi phí. Nhóm vẫn báo cáo MAE, RMSE, sMAPE, và xếp hạng không đổi. |
| Q5 | Vì sao lại dời lịch +1 ngày? Có phải chỉnh theo kết quả kiểm tra không? | Với nhãn gốc, ngày thấp nhất rơi vào 24/12 và đỉnh tuần rơi vào thứ Năm, không khớp hành vi ở Anh. Khi dời +1, các mẫu khớp: thấp nhất vào 25/12, 26/12, 1/1; đỉnh thứ Sáu. Quyết định được kiểm chứng bằng CV trên tập huấn luyện và xác thực (19.06 → 18.86), không dùng tập kiểm tra. Quyết định này được ghi trong nhật ký quyết định. |
| Q6 | Siêu tham số chọn thế nào? Có quá khớp không? | Chọn theo WAPE CV trung bình 4 fold. Đường cong xác thực của cây quyết định có dạng chữ U (tốt nhất ở độ sâu 8, quá khớp ở độ sâu 24); KNN tốt nhất ở k = 40; SVR tốt nhất ở C = 0.1. Bảng huấn luyện / CV / kiểm tra: XGBoost 12.0 / 18.8 / 16.1, RF 10.4 / 19.1 / 16.6, cho thấy quá khớp nhẹ ở RF. |
| Q7 | Sao WAPE huấn luyện của KNN bằng 0? | Với trọng số nghịch đảo khoảng cách, mỗi điểm huấn luyện là láng giềng của chính nó ở khoảng cách 0, nên dự đoán đúng tuyệt đối. Sai số huấn luyện của KNN vì vậy không có ý nghĩa; chỉ CV mới đánh giá được. |
| Q8 | Ridge chọn α = 10⁴ mà đường cong phẳng? | Có khoảng 393 nghìn dòng và khoảng 50 đặc trưng đã chuẩn hóa, nên X^TX đủ điều kiện và phạt L2 gần như không đổi nghiệm. Sai số huấn luyện và CV của Ridge cùng cao, tức mô hình bị giới hạn bởi bias. Cần mô hình phi tuyến chứ không cần điều chuẩn mạnh hơn. |
| Q9 | Với 12 ngày gốc, kiểm định có đáng tin không? | Đó là lý do CI rộng (XGBoost so với Naive: [−26.9; −6.0]). Nhóm dùng ba kiểm định bổ sung nhau: bootstrap theo ngày gốc (B = 2000, p hiệu chỉnh +1), kiểm định đổi dấu chính xác (2¹² hoán vị), và Diebold–Mariano trên 84 ngày (Newey–West, HLN). Cả ba đều được hiệu chỉnh Holm. XGBoost thắng mọi mô hình ở cả ba loại kiểm định. |
| Q10 | XGBoost và RF khác nhau không? | Có ý nghĩa thống kê (ΔWAPE −0.51, CI [−0.91; −0.10], p Holm 0.015, XGBoost tốt hơn ở 9/12 ngày gốc) nhưng rất nhỏ về thực tế. Ở tầng quyết định, chi phí chồng lấn: 1 000.0 ± 24.9 so với 1 011.8 ± 30.3. |
| Q11 | SHAP nói độ trễ cùng thứ chiếm 51%, sao bỏ đi chỉ tệ thêm 0.24 điểm? | SHAP đo mô hình *đang dựa vào* đặc trưng nào. Ablation đo đặc trưng nào *không thay thế được*. Thống kê cửa sổ trượt và thứ trong tuần mang thông tin gần tương tự, nên khi bỏ độ trễ cùng thứ, mô hình chuyển sang dùng chúng. Đây là hệ quả của đặc trưng tương quan. |
| Q12 | Vì sao DL không vượt XGBoost? | Tập huấn luyện chỉ có một mùa Giáng sinh. Ở tuần Giáng sinh, cả hai mạng sai khoảng 41% so với 27% của XGBoost. Ba tuần sau đó, cửa sổ đầu vào của LSTM vẫn chứa đoạn bất thường nên LSTM sai 24–25% (XGBoost 11.5–14.2%). Trên các ngày gốc sạch, TCN tốt nhất (14.02% so với 14.25%). TCN so với XGBoost không khác biệt có ý nghĩa sau Holm. |
| Q13 | Conformal là gì? Sao P90 chỉ phủ 0.876? | Conformal lấy phân vị thực nghiệm của phần dư chuẩn hóa ngoài mẫu (trên tập xác thực, theo từng h), rồi cộng vào dự báo điểm. Bảo đảm độ phủ chỉ đúng khi dữ liệu hoán đổi được; Giáng sinh vi phạm giả định này. Khi bỏ Giáng sinh, độ phủ là 0.896. |
| Q14 | Vì sao Gaussian MLE cho dải quá rộng? | Phần dư có độ nhọn dư 6.6 (đuôi dày). MLE của σ bị các điểm ở đuôi kéo lớn ra, nên P80 và P90 phủ 0.854 và 0.925. Đây là ví dụ cho việc giả định phân phối sai làm ước lượng lệch. |
| Q15 | Bài toán phân lớp: sao không báo accuracy? | Mô hình luôn đoán "không đột biến" đạt accuracy 85.8% nhưng recall bằng 0. Với lớp dương chỉ chiếm 14%, nhóm dùng PR-AUC (mức cơ sở 0.142), F1 và chi phí. RF đạt PR-AUC 0.654, hồi quy logistic 0.578. |
| Q16 | Ngưỡng phân lớp chọn thế nào? | Chọn trên tập xác thực để cực tiểu chi phí kỳ vọng với c_FN = 5, c_FP = 1. Ngưỡng Bayes lý thuyết là 1/6 ≈ 0.167; hồi quy logistic và RF chọn 0.18, gần đúng giá trị này, nghĩa là xác suất đã được hiệu chỉnh tốt. Naive Bayes cần ngưỡng 0.90 vì giả định độc lập bị vi phạm. |
| Q17 | Vì sao chọn k = 4 cho K-Means? | Silhouette thật ra cao nhất ở k = 3 (0.204, so với 0.142 ở k = 4). k = 4 được chọn trước khi phân tích. Ảnh hưởng nhỏ, vì các đặc trưng cụm chỉ chiếm khoảng 2.3% tỷ trọng SHAP. Đây là hạn chế đã ghi trong báo cáo. |
| Q18 | Tiết kiệm 13% có thật không, khi chi phí do nhóm đặt? | Đó là số mô phỏng. Phân tích độ nhạy cho thấy P4 rẻ hơn P2 ở 24/25 tổ hợp (p/h, f). Khi p/h = 50 và f = 8, mức phục vụ tụt còn 26%, nên cần thêm ràng buộc mức phục vụ tối thiểu. Kết luận định tính đứng vững; con số % chỉ có tính minh họa. |
| Q19 | Sao P4 thiếu tiền nhiều hơn P2 (14.0 so với 9.2 ATM-ngày)? | Đây là đánh đổi có chủ đích: với p/h ≈ 300 và f = 2, thiếu một ít tiền rẻ hơn đi thêm lượt. Mức phục vụ vẫn tương đương (99.83 so với 99.82), chi phí thiếu tiền thậm chí thấp hơn (22.0 so với 23.6), tiền nhàn rỗi giảm 28% và số lượt giảm từ 506 xuống 447. |
| Q20 | WAPE tốt hơn có chắc cho chi phí thấp hơn không? | Với residual riêng, chi phí tăng đơn điệu theo WAPE (Spearman 1.0). Thiết kế 2×2 cho thấy: chênh lệch lớn (Naive so với XGBoost) do dự báo điểm quyết định; giữa các mô hình tốt (WAPE 16.1–17.8%), chi phí với residual chung chỉ nằm trong khoảng 1 001.6–1 011.4. Phân phối sai số cũng quan trọng: dự báo TB cùng thứ dùng residual của XGBoost thì số ATM-ngày thiếu tiền tăng từ 6.8 lên 34.4. |
| Q21 | Sao P4 lại rẻ hơn P* ở S4? | P* chỉ nhìn trước 7 ngày và bị giới hạn 3 giây mỗi lần giải (78% số lần chạm giới hạn ở S4, gap 3.0%). P* là mức tham chiếu, không phải cận dưới. |
| Q22 | Dữ liệu Anh 1996–98 áp dụng cho Việt Nam được không? | Không áp dụng trực tiếp các con số. Phương pháp (đặc trưng lịch, chống rò rỉ, phân vị, MILP) chuyển sang được, nhưng cần lịch Tết âm lịch, chu kỳ lương Việt Nam và dữ liệu thật. |
