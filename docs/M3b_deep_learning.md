# M3b — Deep Learning: LSTM và TCN

*Số liệu sinh từ notebook `03b_deep_learning` chạy trên **Kaggle GPU** (version 2, 15 phút, sau khi sửa theo các bản review): [ATM 03b Deep Learning](https://www.kaggle.com/code/syngucii/atm-03b-deep-learning). Bảng số liệu: `reports/tables/m3b_*.csv`. Hình: `reports/figures/m3b_learning_curves.png`, `m3b_dl_vs_ml.png`.*

## 1. Vì sao thêm DL, và cách so sánh công bằng
- **Bối cảnh nghiên cứu:**
  - Bandara, Bergmeir & Smyl (arXiv 1710.03222) huấn luyện một LSTM chung cho nhiều chuỗi trên chính bộ NN5. LSTM cạnh tranh được nhưng không vượt ETS.
  - Vangala & Ravi (2020) dùng dữ liệu ATM ở Ấn Độ: LSTM và 1D-CNN không khác Random Forest có ý nghĩa thống kê.
  - BTL kiểm tra lại câu hỏi này trên NN5 với một khung đánh giá chặt chẽ.
- **Cùng tập thông tin với XGBoost.** Đầu vào của mạng gồm:
  - 56 ngày lịch sử kết thúc tại ngày gốc t0, chia cho mean 28 ngày;
  - cờ ngày có quan sát thật;
  - thứ trong tuần (sin/cos);
  - lịch của 7 ngày mục tiêu: thứ, ngày trong tháng, tháng, lễ GB, khoảng cách đến/từ Giáng sinh;
  - embedding ATM.
- **Không leakage.** Test `tests/test_deep.py` chứng minh: thay toàn bộ dữ liệu sau t0 thì đầu vào không đổi, và cửa sổ kết thúc đúng tại t0.
- **Cùng khung đánh giá.** Dùng chung tập kiểm tra: 12 ngày gốc theo tuần và một bản với ngày gốc hằng ngày, cùng các chỉ số và kiểm định với notebook 02–03.

## 2. Kiến trúc và huấn luyện
| | **LSTM** | **TCN** (Temporal Convolutional Network) |
|---|---|---|
| Bộ mã hóa chuỗi | 2 lớp LSTM, 64 đơn vị ẩn, đọc 56 ngày | 5 khối tích chập nhân quả giãn (dilation 1, 2, 4, 8, 16), 32 kênh; receptive field 125 ngày |
| Đầu ra | trạng thái cuối + embedding ATM (8 chiều) + lịch 7 ngày → MLP 128 → 7 giá trị | như LSTM |
| Dạng dự báo | **nền mùa vụ** (TB 4 tuần cùng thứ) + **phần hiệu chỉnh** do mạng học | như LSTM |

- **Loss:** L1 có mask trên y/scale. Đây là xấp xỉ của WAPE; các ngày đã điền khuyết bị loại khỏi loss.
- **Tối ưu:** AdamW (lr 1e-3, weight decay 1e-4), ReduceLROnPlateau, gradient clipping.
- **Dừng sớm:** theo validation với origin hằng ngày (patience 10).
- **Ensemble 3 seed** cho mỗi kiến trúc, để kết quả không phụ thuộc may rủi của một seed.
- **Quy trình 3 bước** (giống notebook 03):
  1. Học trên train, dừng sớm theo validation.
  2. Học lại trên train + validation: mỗi seed chạy đúng số epoch tốt nhất của nó và lặp lại đúng lịch learning rate đã ghi ở bước 1, rồi chạy trên tập kiểm tra.
  3. Học lại trên dữ liệu đến hết backtest, rồi dự báo cho giai đoạn mô phỏng (đầu vào của notebook 04b).

| Mạng | Epoch tốt nhất (3 seed) | Val L1 tốt nhất | Thời gian / seed (GPU) |
|---|---|---|---|
| LSTM | 39, 30, 30 | 0.160–0.161 | khoảng 30–37 giây |
| TCN | 33, 57, 57 | 0.151–0.152 | khoảng 46–72 giây |

## 3. Kết quả trên tập kiểm tra (WAPE %)

| Mô hình | 111 ATM | Bỏ Giáng sinh | Ngày gốc sạch (≥ 1998-02-01) | Mạng lưới 20 ATM |
|---|---|---|---|---|
| XGBoost (L1) | **16.10** | **14.40** | 14.25 | **15.11** |
| Random Forest | 16.61 | 14.63 | 14.33 | 15.64 |
| Tổ hợp XGB + LSTM | 17.29 | 15.61 | 14.18 | 16.37 |
| TCN | 18.01 | 15.20 | **14.02** | 17.30 |
| LSTM | 20.68 | 18.52 | 14.77 | 19.70 |
| Ridge | 21.83 | 18.01 | 16.44 | 21.27 |

**Kiểm định** (bootstrap theo ngày gốc B = 2000 và Diebold–Mariano, cả hai hiệu chỉnh Holm):

| So sánh | ΔWAPE [CI 95%] | p Holm bootstrap / DM | Kết luận |
|---|---|---|---|
| TCN − XGBoost | +1.91 [+0.11, +4.24] | 0.064 / 0.164 | Không khác biệt có ý nghĩa |
| LSTM − XGBoost | +4.58 [+1.67, +8.04] | 0.008 / 0.026 | LSTM kém hơn |
| TCN − Ridge | −3.82 [−5.12, −2.65] | 0.008 / < 0.001 | TCN tốt hơn |
| LSTM − Ridge | −1.15 [−3.69, +1.55] | 0.414 / 0.479 | Không khác biệt |
| LSTM − TCN | +2.67 [+0.88, +4.87] | 0.008 / 0.067 | LSTM kém hơn (bootstrap) |
| Tổ hợp − XGBoost | +1.19 [+0.15, +2.44] | 0.060 / 0.144 | Không cải thiện |

## 4. Phân tích lỗi

- **Sai số không tăng theo tầm dự báo.** Với ngày gốc hằng ngày, WAPE gần như phẳng theo h: TCN 17.9–18.7%, LSTM 20.8–21.6%, XGBoost 15.9–16.3%.
  - Bản phân tích cũ (version 1) cho rằng ở h = 7 sai số của DL bùng lên. Kết luận đó đã bị **loại bỏ** sau khi sửa lịch +1 ngày và sửa lịch learning rate khi refit.
- **Tuần Giáng sinh** (ngày gốc 1997-12-22, mạng lưới 20 ATM): LSTM 41.1%, TCN 40.9%, XGBoost 27.4%. Tập huấn luyện chỉ có một mùa Giáng sinh.
- **Ba tuần sau Giáng sinh** (ngày gốc 05/01 đến 19/01): LSTM vẫn sai 23.9–25.1%, trong khi XGBoost chỉ 11.5–14.2%. Cửa sổ đầu vào 56 ngày của LSTM vẫn chứa đoạn Giáng sinh bất thường. TCN hồi phục nhanh hơn (14.4–18.2%).
- **Ngày gốc sạch** (từ 1998-02-01): thứ tự đảo lại, TCN 14.02% tốt nhất.

## 5. Kết luận

1. Ở điều kiện bình thường, một mạng DL thiết kế đúng (TCN, có nền mùa vụ, cùng tập thông tin) ngang hoặc nhỉnh hơn gradient boosting.
2. Trên toàn bộ tập kiểm tra, sự kiện hiếm (Giáng sinh chỉ thấy một lần) làm DL kém XGBoost. Khác biệt có ý nghĩa với LSTM, nhưng không có ý nghĩa với TCN sau hiệu chỉnh Holm.
3. Ở tầng quyết định (RQ3, notebook 04b), TCN và LSTM có chi phí trong cùng nhóm với XGBoost và RF khi dùng chung residual. Xem `docs/report/BaoCao_BTL.md`, mục 5.6 và 6.4.
