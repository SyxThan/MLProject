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
