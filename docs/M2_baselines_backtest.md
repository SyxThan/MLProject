# M2 — Feature, baseline & khung backtest

*Mọi số liệu sinh từ `notebooks/kaggle/02_features_backtest.ipynb`, lưu ở `reports/tables/m2_*.csv`. Thời gian chạy local khoảng 20 giây.*

## Thiết kế
- **Direct multi-horizon, 1 model global** (`src/forecasting/features.py`). Mỗi dòng dữ liệu tương ứng một bộ (ATM, origin `t0`, h = 1..7), gồm 38 feature:
  - lag theo origin `y[t0−k]`, k ∈ {0..6, 13, 27}
  - lag cùng thứ của ngày mục tiêu `y[target−7k]`, k = 1..8, cùng trung bình 4 và 8 tuần. Lag này luôn có ngày ≤ t0 vì h ≤ 7.
  - rolling mean/std/median 7/14/28 ngày, tính đến t0
  - lịch của ngày mục tiêu: các feature lễ GB, thêm `days_to_christmas` và `days_since_christmas` (đề xuất từ M1)
  - `horizon`
- **Chuẩn hóa:** feature và target đều chia cho `scale` = mean 28 ngày quá khứ của từng ATM.
- **Test leakage** (`tests/test_leakage.py`, notebook tự chạy và dừng nếu test fail):
  1. Đặt `y[t] = t`, rồi kiểm tra mọi feature lag/rolling đều ≤ chỉ số của t0.
  2. Thay toàn bộ dữ liệu sau t0, rồi kiểm tra feature không đổi còn target thì đổi.
  3. Ở các dòng dự báo vượt ngoài dữ liệu, target là NaN và feature vẫn đầy đủ.
  Cả 8/8 test pass.
- **Các giai đoạn:**
  - Ridge được fit trên train (gốc mỗi ngày) và tune alpha trên 8 origin của validation.
  - Model cuối được fit lại trên train+validation, rồi backtest với **12 origin cách nhau 7 ngày** (1997-12-14 → 1998-03-01).
  - Chỉ chấm điểm trên ngày có quan sát thật (9 166/9 324 dòng). Model cũng chỉ học trên target quan sát thật.
- **Backtest bổ sung với origin hằng ngày** (78 origin): các origin tuần đều là Chủ nhật, nên horizon h luôn trùng một thứ cố định (h=4 luôn là thứ Năm). Nếu đọc "sai số theo horizon" từ backtest tuần sẽ bị nhầm với hiệu ứng thứ trong tuần.

## Kết quả backtest (12 origin tuần)
| View | Seasonal Naive | Mean cùng thứ 8 tuần | **Ridge** |
|---|---|---|---|
| 111 ATM — WAPE % | 30.68 | 29.01 | **23.91** |
| 111 ATM, bỏ mùa Giáng sinh | 21.85 | 21.81 | **17.90** |
| Mạng lưới 20 ATM | 29.42 | 28.73 | **23.28** |
| Mạng lưới 20, bỏ Giáng sinh | 20.90 | 21.52 | **17.29** |
| 111 ATM — RMSE | 9.20 | 8.11 | **7.09** |
| 111 ATM — Bias % | +1.52 | +3.27 | −0.83 |

Trên backtest origin hằng ngày, WAPE lần lượt là 31.38 / 29.78 / **24.55**. WAPE của Ridge gần như **không đổi theo horizon** (24.4–24.8 từ h=1 đến h=7). Lý do: thông tin chính nằm ở lag cùng thứ, mà độ "cũ" của lag này không phụ thuộc vào h.

**Mùa Giáng sinh chiếm phần lớn sai số.** Ở origin 1997-12-21, WAPE vọt lên 72.5% (Ridge) và 102.9% (Naive). Với 8 origin từ 1998-01-11 trở đi (đã qua mùa lễ), WAPE của Ridge nằm trong khoảng 14.2–20.6%. Trong 8 tuần này, Seasonal Naive tốt hơn Ridge ở 3 tuần (01-11, 01-18, 01-25). Ridge thắng chủ yếu nhờ các tuần có biến động.

Theo ATM (mạng lưới 20): Ridge có WAPE thấp nhất trên **cả 20/20 ATM**. ATM khó dự báo nhất là T36 (33.9%) và T37 (30.0%), đều thuộc nhóm có CV cao nhất.

## Kiểm định
| So sánh | ΔWAPE (bootstrap, 12 origin) | CI 95% | DM gộp (84 ngày) p |
|---|---|---|---|
| Ridge − Naive | −6.77 | [−12.36, −2.23] | 0.0096 |
| Ridge − Mean cùng thứ | −5.11 | [−6.79, −3.34] | 0.0004 |
| Mean cùng thứ − Naive | −1.67 | [−6.68, 2.43] | 0.47 (không có ý nghĩa) |

DM theo từng horizon (origin hằng ngày): Ridge tốt hơn có ý nghĩa ở **mọi h** (p ≤ 0.019 so với Naive, p ≤ 0.0007 so với mean cùng thứ).

Kết luận sơ bộ: ML tuyến tính đã giảm WAPE khoảng 5–7 điểm % so với baseline nghiệp vụ, và mức giảm này có ý nghĩa thống kê.

## Ghi chú / rủi ro
- **Alpha của Ridge gần như không ảnh hưởng** (WAPE validation 15.30 ở α = 1 và 15.52 ở α = 1e5) vì có khoảng 400k dòng train. Mình chọn α = 1.
- Validation (tháng 10–12/1997) không có Giáng sinh, nên WAPE validation (15.3%) thấp hơn nhiều so với backtest (23.9%). Khi tune RF/XGB ở M3 cần nhớ điều này.
- Per-horizon DM trên origin tuần chỉ có 12 điểm, quá ít nên đã thay bằng bản gộp và bản origin hằng ngày. Long-run variance dùng trọng số Bartlett để luôn dương.

## Artifact
- `artifacts/forecasts_m2_baselines.parquet` và `artifacts/forecasts_m2_baselines_daily_origins.parquet`: theo schema `atm_id, origin_date, target_date, horizon, model, p50, p80, p90, mean` cùng `y_target, y_obs, is_network, is_christmas`
- `artifacts/model_ridge.pkl`
- `reports/figures/m2_wape_horizon_origin.png`, `reports/figures/m2_actual_vs_forecast.png`
- `reports/tables/m2_*.csv` (8 bảng)
