# ATM Cash Management — Dự báo nhu cầu tiền mặt & tối ưu tiếp quỹ ATM

BTL môn Machine Learning. Chuỗi xử lý: dự báo (NN5; các mô hình của môn: OLS/Ridge, KNN, cây quyết định, SVR, Random Forest; XGBoost + 3 cách dự báo phân vị; DL: LSTM, TCN) + bài toán phân lớp phụ (ngày đột biến) → phân bổ ngân sách một kỳ (PuLP) → lập lịch tiếp quỹ rolling horizon (MILP) → mô phỏng vận hành 70 ngày.

- Mọi tham số nằm trong `config/simulation.yaml`. Dữ liệu vận hành là **mô phỏng**, đơn vị "triệu VND mô phỏng".
- Báo cáo: `docs/report/BaoCao_BTL.md` (7 chương, ghép từ `docs/report/parts/` bằng `python scripts/build_report.py`) và `docs/report/Slide_Outline.md` (dàn ý + Q&A). Bảng kết quả tự sinh: `docs/KetQua_Kaggle.md` (`python scripts/make_results_md.py`). Báo cáo từng milestone: `docs/M0…M4_*.md`.

## Cấu trúc
```
config/simulation.yaml     tham số: split, scale_factor, chi phí, ngân sách, kịch bản, seed
src/data                   đọc NN5, điền khuyết chỉ bằng quá khứ, lịch lễ GB, chọn mạng lưới, EDA
src/forecasting            feature Direct multi-horizon, model ML, deep.py (LSTM/TCN), backtest, metric, SARIMA/ETS
src/optimization           allocation.py (Module 2), milp.py (Module 3)
src/simulation             dữ liệu vận hành mô phỏng, kịch bản nhu cầu, simulator, chạy thí nghiệm
tests/                     40 test: leakage (cả cửa sổ DL), điền khuyết, ràng buộc phân bổ, bất biến mô phỏng, metric/kiểm định, phân lớp
notebooks/kaggle/          đợt 1: 01, 02, 03, 03d → đợt 2: 03b, 03c, 04a → đợt 3: 04b; sinh từ scripts/build_notebooks.py
app/                       dashboard Streamlit (6 trang)
artifacts/                 output tải từ Kaggle (/kaggle/working) — không đưa lên git
reports/{figures,tables}/  hình và bảng số liệu dùng trong báo cáo
```

## Chạy trên Kaggle — tự động
Đăng nhập một lần bằng lệnh `kaggle auth login` (trình duyệt sẽ mở trang đăng nhập Kaggle). Sau đó:
```
python scripts/kaggle_push.py all
```
Lệnh này làm lần lượt các bước sau:
1. Tạo, hoặc cập nhật version của, 2 dataset riêng tư: `nn5-daily-atm` (dữ liệu) và `atm-cash-code` (gồm `src/`, `config/`, `tests/`).
2. Đẩy notebook theo thứ tự phụ thuộc. Mỗi lần đẩy tương đương bấm *Save & Run All*, tạo ra một version mới.
3. Chờ từng đợt chạy xong.
4. Kéo output về `artifacts/` và `reports/`.

Có thể chạy từng bước riêng: `datasets`, `push 03b`, `wait 03b`, `status`, `pull 04b`.

| Notebook | Input được gắn tự động | Máy | Thời gian ước tính |
|---|---|---|---|
| `01_data_eda` | 2 dataset | CPU | < 1 phút |
| `02_features_backtest` | 2 dataset | CPU | khoảng 1–2 phút |
| `03_models_tuning` (time-series CV, mô hình của môn, XGBoost, phân vị, kiểm định) | 2 dataset | CPU | khoảng 90 phút |
| `03d_spike_classification` (logistic, NB, SVM, cây, RF) | 2 dataset | CPU | khoảng 10 phút |
| `03b_deep_learning` (LSTM, TCN) | 2 dataset + output 03 | **GPU** | khoảng 15 phút |
| `03c_model_assessment` (learning curve, GD, K-Means, ablation, dời lịch) | 2 dataset + output 03 | CPU | khoảng 18 phút |
| `04a_allocation_main` | 2 dataset + output 03 | CPU, Internet | khoảng 40 phút |
| `04b_sensitivity_rq3` (độ nhạy, đánh đổi, RQ3 2×2) | 2 dataset + output 03 + output 03b | CPU, Internet | khoảng 80 phút |

Các notebook đều bật Internet để cài gói còn thiếu (`highspy`, `holidays`). Tính năng này cần tài khoản Kaggle đã xác minh số điện thoại.

## Chạy local
```
pip install -r requirements.txt
python -m pytest -q tests
streamlit run app/Home.py
```
Dashboard chỉ đọc artifact, không train lại. Trang *Allocation* giải PuLP + CBC ngay tại chỗ.

Tái tạo notebook từ mã nguồn: `python scripts/build_notebooks.py` (hoặc `... 04a 04b`). Chạy thử nhanh notebook 04 với ít seed/kịch bản: đặt biến môi trường `ATM_SMOKE=1`.

## Ghi chú kỹ thuật
- Dùng `pulp<3` (API cổ điển). Với CBC đi kèm PuLP trên Windows, **không** truyền `threads`, vì CBC sẽ bị treo.
- MILP nhiều kỳ dùng HiGHS (`highspy`) qua PuLP; nếu không có `highspy` sẽ tự chuyển sang CBC.
