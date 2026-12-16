# M3 — RF / XGBoost / SARIMA-ETS, dự báo phân vị, SHAP

*Số liệu sinh từ `notebooks/kaggle/03_models_tuning_quantile.ipynb` (chạy local khoảng 7 phút trên 16 CPU), lưu ở `reports/tables/m3_*.csv`. Khung backtest giữ nguyên như M2: Direct multi-horizon, 12 origin tuần, kèm bản origin hằng ngày.*

## Thiết lập
- **Cụm hành vi nhu cầu** (`src/forecasting/clusters.py`): K-Means (k = 4) trên profile của tập train, gồm 7 hệ số thứ trong tuần, 5 hệ số theo khúc ngày trong tháng và CV. Đây là cụm hành vi, **không phải loại vị trí thật**. Cỡ cụm: 42 / 36 / 27 / 6. Cụm nhỏ nhất (6 ATM) chứa cả **T101 và T37**, đúng hai ATM có tương quan riêng với nhau ở M1.
- **XGBoost:** tune 5 cấu hình (lr 0.05, early stopping trên validation). Cấu hình tốt nhất có depth 8, min_child_weight 50, **có `atm_id` dạng categorical**, WAPE validation 14.93 (bản không có atm_id là 15.11). Model cuối dùng 130 cây (best_iter 118 × 1.1).
- **Random Forest:** tune 2 cấu hình. Chọn `max_features` 0.33, `min_samples_leaf` 10, 200 cây, `max_samples` 0.3.
- **SARIMA(1,0,1)(0,1,1)₇ và ETS** (Holt-Winters, trend damped, mùa vụ nhân): fit riêng từng ATM trong 20 ATM mạng lưới, cho từng origin, trên 52 tuần ngay trước t0. Tổng cộng 240 × 2 lần fit, mất 15 giây.
- **Dự báo phân vị (P50/P80/P90), hai cách:**
  - (a) `xgb_quantile`: XGBoost với `reg:quantileerror`, một model cho cả 3 phân vị, sắp xếp lại để các phân vị không cắt nhau.
  - (b) `xgb_conformal`: dự báo điểm XGB cộng phân vị thực nghiệm của residual đã chuẩn hóa, tính riêng theo từng horizon. Residual lấy **out-of-sample trên validation với origin hằng ngày**. Lần chạy đầu dùng origin tuần, mà origin tuần đều là Chủ nhật nên mỗi horizon trùng một thứ cố định, làm độ phủ P90 dao động 0.79–0.96 theo h. Đã sửa.

## Độ chính xác điểm (WAPE %)
| Model | 111 ATM | 111 ATM, bỏ Giáng sinh | Mạng lưới 20 | Mạng lưới 20, bỏ Giáng sinh | 111 ATM, origin hằng ngày |
|---|---|---|---|---|---|
| Seasonal Naive | 30.68 | 21.85 | 29.42 | 20.90 | 31.38 |
| Mean cùng thứ 8 tuần | 29.01 | 21.81 | 28.73 | 21.52 | 29.78 |
| SARIMA | – | – | 25.01 | 17.41 | – |
| ETS | – | – | 26.38 | 18.31 | – |
| Ridge | 23.91 | 17.90 | 23.28 | 17.29 | 24.55 |
| Random Forest | 17.86 | 14.81 | 16.82 | **13.99** | 18.13 |
| **XGBoost** (điểm) | 17.59 | 14.91 | 16.91 | 14.56 | 17.82 |
| XGBoost quantile, lấy P50 | **17.33** | **14.59** | **16.31** | 14.01 | **17.53** |

- **Mô hình cây giảm WAPE khoảng 6 điểm so với Ridge.** Phần lớn mức giảm đến từ **mùa Giáng sinh**: ở origin 1997-12-21, WAPE của XGB là 36% trong khi Ridge 74% và Naive 104% (mạng lưới 20). Ridge là mô hình tuyến tính nên không tận dụng được `days_to/since_christmas`.
- Bỏ Giáng sinh ra, khoảng cách giữa các model hẹp lại: XGB 14.9 so với Ridge 17.9 và SARIMA 17.4.
- WAPE gần như không đổi theo horizon (XGB từ 17.3 ở h=1 lên 18.2 ở h=7).
- Trên mạng lưới 20, model có WAPE thấp nhất ở từng ATM: xgb_quantile 9 ATM, RF 7 ATM, xgb_conformal (cùng giá trị điểm với XGB) 4 ATM.
- P50 của quantile XGB có WAPE thấp hơn XGB điểm một chút. Lý do: tối thiểu sai số tuyệt đối khớp với WAPE hơn là tối thiểu bình phương sai số.

## Kiểm định (XGBoost điểm so với các model khác)
| So với | ΔWAPE bootstrap [CI 95%] | DM gộp p (84 ngày) |
|---|---|---|
| Seasonal Naive | −13.09 [−23.67, −5.39] | 0.0048 |
| Mean cùng thứ | −11.42 [−18.32, −6.33] | 0.0004 |
| Ridge | −6.31 [−11.94, −2.68] | 0.011 |
| Random Forest | −0.27 [−0.80, +0.21] | 0.32 → **không khác biệt** |
| SARIMA (mạng lưới 20) | – | 0.025 |
| ETS (mạng lưới 20) | – | 0.016 |

## Dự báo phân vị (backtest, 111 ATM)
| | Coverage P50 | Coverage P80 | Coverage P90 | sPinball P80 % | sPinball P90 % |
|---|---|---|---|---|---|
| xgb_quantile | 0.513 | 0.725 | 0.817 | 6.79 | 4.82 |
| **xgb_conformal** | 0.532 | **0.783** | **0.881** | **6.63** | **4.56** |

- **xgb_quantile hẹp có hệ thống:** độ phủ thực tế của P90 chỉ 0.82, kể cả khi bỏ Giáng sinh (0.83). Trên validation, độ phủ P90 cũng chỉ 0.87.
- **Conformal gần mức danh nghĩa hơn và có pinball thấp hơn.** Sau khi sửa lỗi ở trên, độ phủ ổn định theo h (P90 0.871–0.887). Khi bỏ Giáng sinh, độ phủ là 0.79 / 0.89.
- → **Đề xuất cho M4:** dùng `xgb_conformal` làm nguồn D ứng với `service_quantile`. Giữ `xgb_quantile` làm phương án đối chiếu.

## RQ1 — Yếu tố nào quyết định dự báo? (SHAP, 5 000 dòng backtest)
| Nhóm feature | Tỷ trọng mean \|SHAP\| |
|---|---|
| Lag cùng thứ `y[target−7k]` | 53.6% |
| Ngày lễ / Giáng sinh | 20.5% |
| Lịch tháng (day_of_month, month) | 8.8% |
| Thứ trong tuần | 6.4% |
| Định danh ATM / cụm | 5.1% |
| Rolling stats | 5.1% |
| Lag gần origin `y[t0−k]` | 0.5% |

- Feature đơn lẻ quan trọng nhất là `sdw_mean_8` (TB 8 tuần cùng thứ), tiếp theo là `days_since_christmas`, `sdw_1`, `day_of_month`.
- **Lag gần gần như vô dụng** (0.5%): thông tin nằm ở chu kỳ tuần, không ở vài ngày vừa qua. Điều này khớp với việc WAPE không đổi theo horizon.
- Kết quả này cũng cho thấy chiến lược Direct không bị thiệt so với Recursive: Recursive chỉ có lợi khi lag gần quan trọng. Mình **chưa chạy Recursive** (đề xuất bỏ qua).

## Dự báo cho mô phỏng (đầu vào M4)
- Fit lại trên dữ liệu đến hết backtest (1998-03-08), giữ nguyên siêu tham số. Sinh dự báo cho **70 origin hằng ngày** (1998-03-08 → 05-16), gồm 7 model: Naive, mean cùng thứ, Ridge, RF, XGB, xgb_quantile, xgb_conformal. Assert xác nhận không model nào thấy target của holdout.
- Conformal cho holdout được hiệu chỉnh lại bằng residual out-of-sample trên backtest (origin hằng ngày), với P80 khoảng +0.15 và P90 khoảng +0.26 (tính theo scale). Bộ residual này **có cả Giáng sinh** nên khá rộng, và có thể bảo thủ cho giai đoạn tháng 3–5. Mình chọn không loại bớt dữ liệu để tránh tự tay chọn mẫu.
- Để tham khảo, WAPE trên holdout (mạng lưới 20, ngày có quan sát): XGB 16.6, RF 16.7, mean cùng thứ 18.0, Ridge 18.1, Naive 24.1. Không dùng số này để chọn model.

## Artifact
- `artifacts/forecasts.parquet` (backtest, origin tuần, gồm cả SARIMA/ETS), `artifacts/forecasts_backtest_daily.parquet`, **`artifacts/forecasts_holdout.parquet`** (đầu vào M4)
- `artifacts/models_m3.pkl` (85 MB, không gồm RF vì RF quá nặng và fit lại nhanh), `artifacts/demand_clusters.csv`
- `reports/figures/m3_shap_bar.png`, `m3_shap_beeswarm.png`, `m3_accuracy_coverage.png`, `m3_quantile_band.png`
- `reports/tables/m3_*.csv` (14 bảng)

## Rủi ro / ghi chú
- Early stopping của XGB chỉ dừng ở khoảng 100 cây, vì validation (tháng 10–12) không có Giáng sinh. Model vẫn học được hiệu ứng Giáng sinh, nhưng chỉ từ một năm duy nhất (1996).
- Thời gian chạy trên Kaggle ước tính 15–25 phút với 4 CPU, vẫn dưới giới hạn 2 giờ. Mình chưa đo thực tế.
