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
