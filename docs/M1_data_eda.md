# M1 — Dữ liệu & EDA

*Mọi số liệu dưới đây được sinh ra từ `notebooks/kaggle/01_data_eda.ipynb` và lưu ở `reports/tables/m1_*.csv`. Các thống kê mô tả chỉ tính trên **cửa sổ phân tích = train + validation** (1996-03-18 → 1997-12-14). Riêng hình 1 vẽ cả 4 split để minh họa cách chia.*

## Pipeline dữ liệu
1. Đọc bản có missing, gồm 111 chuỗi × 791 ngày.
2. Coi ô `?` và ô bằng 0 là khuyết, gắn cờ `is_imputed`. Tổng cộng **2 096 ô (2.4%)** được điền bằng median các ngày cùng thứ trong quá khứ (`tests/test_imputation.py`). Tỷ lệ điền theo split: train 2.6%, validation 3.6%, backtest 1.7%, holdout 0.7%.
3. Lịch lễ GB (England): 36 ngày trong giai đoạn dữ liệu. Feature lịch gồm `day_of_week, day_of_month, month, is_weekend, is_holiday_gb, days_to/from_holiday` (cắt ở 30). Đây đều là thông tin biết trước nên không gây leakage.
4. Mạng lưới 20 ATM: chia theo tứ phân vị CV **chỉ tính trên train**, lấy 5 ATM/nhóm với seed 42. Test `test_network_selection_ignores_post_train_data` xác nhận dữ liệu sau train không ảnh hưởng đến việc chọn. Danh sách ở `artifacts/network_atms.csv`.

## Phát hiện chính
| # | Biểu đồ | Phát hiện | Hệ quả cho M2–M4 |
|---|---|---|---|
| 1 | Tổng mạng lưới | Mức nền khá ổn định, trend 1997 tăng nhẹ. **Giáng sinh** tăng vọt rồi sụt mạnh đầu tháng 1 (cả năm 1996 và 1997). Backtest chứa Giáng sinh 1997 | Cần feature mùa lễ (đề xuất `days_to_christmas`). Bảng metric sẽ báo thêm kết quả bỏ riêng tuần lễ |
| 2 | Thứ trong tuần | Thứ Năm 1.50×, thứ Sáu 1.30×, thứ Tư 1.07×; thứ Bảy thấp nhất 0.71×, thứ Hai 0.78× (so với TB của ATM) | Seasonal Naive y[t−7] là baseline mạnh. Policy tiếp quỹ cần biết đỉnh thứ Năm–Sáu |
| 3 | Ngày trong tháng | Cuối tháng (26–31) cao hơn 6–10%, thấp nhất ngày 8 (0.91×) và ngày 15 (0.92×) | Giữ `day_of_month`. Đây là hiệu ứng ngày lương, khớp với Žylius 2015 |
| 4 | Biến động theo ATM | CV từ 0.25 đến 0.60, không tương quan rõ với mức TB. 20 ATM mạng lưới phủ đủ dải CV (0.32–0.60) | Mạng lưới đa dạng đúng như thiết kế |
| 5 | Tương quan giữa ATM | Trên dữ liệu thô: median 0.62, phần lớn do chung mùa vụ tuần. Sau khi sai phân lag-7: median **0.21**. T101 và T37 tương quan với nhau (≈0.75) nhưng yếu với các ATM khác | Phần lớn đồng biến là do lịch, vì vậy cần **sinh kịch bản theo từng ATM** khi tính phân vị tổng. Nên gom cụm theo profile (T101/T37 có thể là một cụm riêng) |
| 6 | STL (chu kỳ 7) | Độ mạnh mùa vụ tuần **0.89**, độ mạnh trend 0.40. Phần dư lớn tập trung quanh Giáng sinh và Phục sinh | Chuẩn hóa target theo mean 28 ngày quá khứ là phù hợp |
| A1 | Missing / số 0 | Missing đồng loạt chỉ xảy ra trên 9 ngày. 2 ngày trong số đó là thứ Bảy trước bank holiday tháng 5/1996. Số 0 rải rác, không theo cụm | Nhiều khả năng là lỗi thu thập dữ liệu chứ không phải do nhu cầu. Điền bằng quá khứ là hợp lý |

**Hiệu ứng ngày lễ** (so với TB cùng ATM, cùng thứ): ngày lễ 1.06×, 1–2 ngày trước 1.01×, 1–2 ngày sau 0.95×. Bank holiday đơn lẻ có tác động **nhỏ**. Tác động lớn nằm ở **mùa Giáng sinh**, một giai đoạn kéo dài nhiều ngày. Đây là lý do nên thêm feature riêng cho mùa này ở M2.

## Artifact
- `artifacts/`: `nn5_clean.parquet` (cột `y, y_raw, is_imputed, split`), `calendar_gb.parquet`, `network_atms.csv`
- `reports/figures/`: 01–06 + A1
- `reports/tables/`: `m1_*.csv` (9 bảng)

## Rủi ro / câu hỏi
- Notebook đã chạy local (8.5 giây) và mô phỏng đúng cấu trúc Kaggle. **Mình chưa chạy được trên Kaggle thật** vì cần bạn upload 2 dataset (xem README).
- Giáng sinh trong train chỉ có 1 lần (1996). Model sẽ học hiệu ứng này từ một mẫu duy nhất, nên sai số tuần lễ trong backtest có thể cao.
