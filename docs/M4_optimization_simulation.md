# M4 — Phân bổ, lập lịch rolling horizon & mô phỏng vận hành

> **Cập nhật:** kết quả chính thức của BTL là lần chạy **trên Kaggle**, ở file `docs/KetQua_Kaggle.md` (tự sinh từ bảng). Lần chạy đó có thêm LSTM, TCN và ensemble trong RQ3. Số dưới đây là lần chạy local, lệch khoảng ±1% do giới hạn thời gian giải MILP.
>
> **Cập nhật quan trọng (tinh chỉnh ROP):** ở các lần chạy dưới đây, ROP (P2, P3) dùng $z = 1.645$, $c = 4$ chưa tinh chỉnh. Lần chạy Kaggle mới nhất tinh chỉnh $z$ và $c$ trên giai đoạn kiểm tra (P2d, P3d là bản mặc định cũ). Khi đó P4 **đắt hơn** ROP đã tinh chỉnh ở S1, S3, S5 (1.4–4.5%) và **rẻ hơn** ở S2, S4, S6 (5.3–12.0%). Các kết luận "P4 rẻ nhất ở 6/6 kịch bản" và "tiết kiệm ở 24/25 ô" bên dưới chỉ đúng khi so với ROP mặc định. Xem Chương 6 của `docs/report/BaoCao_BTL.md`.

*Số liệu sinh từ `notebooks/kaggle/04a_allocation_main_experiment.ipynb` (11.8 phút) và `04b_sensitivity_tradeoff_rq3.ipynb` (11.0 phút), chạy local trên 16 CPU. Ước tính mỗi notebook mất khoảng 45–50 phút trên 4 CPU của Kaggle. Kết quả lưu ở `reports/tables/m4_*.csv` và `artifacts/simulation_results_{main,analysis}.parquet`.*
*Mọi dữ liệu vận hành (sức chứa, tồn đầu, thời gian phục vụ, chi phí) là **mô phỏng**, không phải dữ liệu ngân hàng. Đơn vị: "triệu VND mô phỏng" (mVND) = giá trị NN5 × 10.*
*Lưu ý về tái lập: mỗi lần giải MILP bị giới hạn 3 giây, nên nghiệm phụ thuộc tốc độ máy. Giữa hai lần chạy toàn bộ, chi phí trung bình của P4/P* lệch khoảng ±1%. Mọi kết luận dưới đây đều vượt biên độ này, trừ những chỗ ghi rõ.*

## 1. Thiết kế

| Thành phần | Cài đặt |
|---|---|
| Mạng lưới | 20 ATM (M1), 70 ngày `simulation_holdout` (1998-03-09 → 05-17), nhu cầu thật từ NN5 |
| Dữ liệu vận hành (mô phỏng) | K = U(4,6) × nhu cầu TB ngày (train), làm tròn 50; tồn đầu = U(0.4,0.8)·K; τ = U(0.5,1.5) giờ; 1 tổ áp tải làm 8 giờ/ngày; lead time 1 ngày |
| Chi phí (mô phỏng) | h = 0.000164 mỗi mVND mỗi ngày (6%/năm), p = 0.05 mỗi mVND thiếu (p/h ≈ 305), f = 2 mỗi lượt |
| Ngân sách | `new_cash`: tổng tiền nạp mỗi ngày ≤ B = **1.25** × nhu cầu TB ngày của mạng lưới (train) = 4 419 mVND |
| Seed | 5 bộ dữ liệu vận hành (seed 42–46); nhu cầu thật và dự báo giống nhau giữa các seed (so sánh theo cặp) |

**Trình tự mỗi ngày:** chuyến đã đặt đến nơi và được nạp; phần không vừa ATM được trả về quỹ → nhu cầu thật phát sinh, phần thiếu bị mất → cuối ngày tính chi phí giữ tiền → policy chỉ thấy dự báo lập tại ngày đó và đặt chuyến đến sau L ngày. Simulator có assert so khớp ngày gốc của dự báo với ngày ra quyết định, nên policy không thể dùng dự báo lập sau ngày hôm đó (`tests/test_simulation.py`).

**Nhu cầu đưa vào tối ưu — không cộng P90 từng ngày.**
- Mỗi ngày gốc, mỗi ATM: lấy 300 vector sai số tương đối 7 ngày liên tiếp (out-of-sample, từ backtest với origin hằng ngày của M3) và áp lên dự báo điểm để tạo kịch bản.
- `D_eff_k` = Q_q(nhu cầu tích lũy đến ngày k) − Q_q(nhu cầu tích lũy đến ngày k−1).
- Có test xác nhận phân vị tổng tuần nhỏ hơn rõ rệt so với tổng P90 từng ngày.

**Chính sách:**

| Mã | Cách ra quyết định |
|---|---|
| P1 | Chia ATM thành 3 nhóm luân phiên. Mỗi ngày nạp cho một nhóm, chia đều ngân sách (giới hạn bởi chỗ trống) |
| P2 | ROP: `ROP = μ_{L+1} + z·σ_{L+1}`, nạp lên `S = μ_{L+4} + z·σ_{L+4}` ≤ K, z = 1.645; μ, σ từ mean cùng thứ 8 tuần + kịch bản residual |
| P3 | Như P2, nhưng μ, σ lấy từ XGBoost |
| **P4** | XGBoost + kịch bản residual (P90 tích lũy) + **MILP 7 ngày, giải lại mỗi ngày**, chỉ thực thi quyết định ngày đầu. Chuyến chưa đến được giữ cố định |
| P* | MILP rolling giống P4 nhưng dùng nhu cầu thật (biết trước) |

P1–P3 khi vượt ngân sách, giờ làm của tổ áp tải hoặc V_max sẽ ưu tiên các ATM có ít ngày đủ tiền nhất.

**Solver — đã đổi so với đề bài:**
- Model PuLP giữ nguyên, solver mặc định là **HiGHS**, CBC làm dự phòng.
- Benchmark (20 ATM × 7 ngày): CBC chạm giới hạn 30 giây ở 6/6 bài, vẫn cách tối ưu 2–9%. HiGHS đạt mục tiêu bằng hoặc tốt hơn, phần lớn dưới 10 giây.
- Nguyên nhân CBC bị treo trên Windows: tùy chọn `threads=1`, đã bỏ.
- Mỗi lần giải giới hạn 3 giây, gap 2%. Thử với 1 / 3 / 10 giây: gap trung bình 1.6 / 1.0 / 0.9%, chi phí cuối chênh nhau dưới 1.3%.

## 2. Module 2 — phân bổ một kỳ (ngày đầu holdout, seed 42)
- Đầu vào: P90 của nhu cầu tích lũy 3 ngày, ngân sách 4 419. Kết quả: nạp **12/20 ATM, tổng 1 602 mVND**, thiếu hụt dự kiến bằng 0. Ngân sách không bị ràng buộc (giá trị biên = 0). `check_solution` không phát hiện vi phạm ràng buộc nào.
- **Quét ngân sách** (`m4_budget_sweep.csv`): B = 0 → thiếu dự kiến 1 602; B = 1 105 → 513; từ B ≥ 2 210 thì không thiếu. Khi ngân sách bị ràng buộc, giá trị biên ≈ **−0.03 mVND chi phí trên mỗi mVND ngân sách** (đã trừ chi phí lượt). Hai cách định nghĩa ngân sách (`new_cash` / `network_cash` = tồn hiện có + B) cho cùng nghiệm.
- *Sửa lỗi:* ban đầu bước Δ = 1% B quá nhỏ để bù chi phí một lượt tiếp quỹ, nên giá trị biên hiện 0 dù ngân sách đang bị ràng buộc. Đã đổi thành Δ = max(100, 1% B).

## 3. Kết quả chính (trung bình 5 seed; đầy đủ ± std ở `m4_main_mean_std.csv`)

**Tổng chi phí** (mVND mô phỏng):

| Kịch bản | P1 | P2 | P3 | **P4** | P* |
|---|---|---|---|---|---|
| S1 bình thường | 1 601.6 | 1 152.8 | 1 103.5 | **1 007.4** | 896.4 |
| S2 nhu cầu +20% | 2 990.9 | 1 733.2 | 1 731.3 | **1 679.4** | 1 537.0 |
| S3 đột biến (4 ATM × 3 ngày ×2) | 1 680.1 | 1 159.5 | 1 112.6 | **1 044.0** | 903.5 |
| S4 ngân sách −30% | 3 625.3 | 2 977.7 | 3 011.2 | **2 902.8** | 2 966.4 |
| S5 lead time 2 ngày | 2 082.7 | 1 185.1 | 1 146.6 | **1 087.6** | 908.8 |
| S6 tối đa 5 lượt/ngày | 2 777.9 | 1 211.1 | 1 231.4 | **1 115.2** | 952.6 |

**Service level %:**

| Kịch bản | P1 | P2 | P3 | P4 | P* |
|---|---|---|---|---|---|
| S1 | 95.70 | 99.87 | 99.91 | 99.87 | 99.95 |
| S2 | 87.58 | 95.33 | 95.32 | 95.67 | 96.59 |
| S3 | 95.14 | 99.83 | 99.79 | 99.65 | 99.95 |
| S4 | 80.14 | 82.50 | 82.25 | 82.95 | 82.68 |
| S5 | 91.81 | 99.55 | 99.61 | 99.53 | 99.95 |
| S6 | 84.85 | 96.87 | 96.67 | 97.54 | 98.59 |

**S1 chi tiết:** tiền nhàn rỗi TB của mạng lưới là P1 8 255 / P2 10 194 / P3 9 902 / **P4 7 314** / P* 5 243. Lượt tiếp quỹ là 467 / 509 / 489 / **453** / 415. Số ATM-ngày thiếu tiền là 94.0 / 6.6 / 4.8 / **9.4** / 10.8.

**Mức tiết kiệm của P4, so sánh theo cặp từng seed** (`m4_savings.csv`, mean ± std):

| Kịch bản | so với P1 | so với P2 | so với P3 | P4 cao hơn P* | P3 cao hơn P* |
|---|---|---|---|---|---|
| S1 | 37.1 ± 0.9% | **12.5 ± 3.2%** | **8.6 ± 2.7%** | 12.4% | 23.1% |
| S2 | 43.8 ± 1.0% | 3.1 ± 1.2% | 2.9 ± 2.7% | 9.3% | 12.6% |
| S3 | 37.9 ± 0.8% | 9.8 ± 3.9% | 6.1 ± 2.3% | 15.6% | 23.2% |
| S4 | 19.9 ± 0.5% | 2.5 ± 0.9% | 3.6 ± 0.9% | **−2.1%** | 1.5% |
| S5 | 47.7 ± 1.5% | 8.2 ± 2.0% | 5.1 ± 1.6% | 19.7% | 26.1% |
| S6 | 59.9 ± 1.7% | 7.7 ± 5.5% | 9.3 ± 3.5% | 17.1% | 29.1% |

**Đọc kết quả:**
- **P4 rẻ nhất trong 4 chính sách thực tế ở cả 6 kịch bản.** Nguồn tiết kiệm là ít lượt tiếp quỹ hơn và ít tiền nhàn rỗi hơn: ở S1, P4 giữ ít hơn P2 khoảng 28% tiền nhàn rỗi.
- **Cái giá:** ở S1, P4 có nhiều ATM-ngày thiếu tiền hơn P2/P3 (9.4 so với 6.6/4.8), dù service level ngang nhau (99.87%). Đây là đánh đổi có chủ đích của tối ưu: với p/h ≈ 305 và f = 2, thiếu một ít tiền rẻ hơn thêm lượt hoặc giữ thêm tiền. Phần 4 cho thấy kết luận phụ thuộc tỷ lệ chi phí.
- Lợi thế của P4 lớn nhất khi hệ thống còn dư địa (S1, S3, S5). Lợi thế nhỏ nhất khi bị bó bởi ngân sách (S4) hoặc khi nhu cầu đột ngột tăng 20% (S2): dự báo chỉ bắt kịp dần qua lag. Ở S2 và S6, độ lệch chuẩn của mức tiết kiệm so với P3 lớn, nên khác biệt chưa chắc chắn.
- **P\* không phải cận dưới tuyệt đối.** Ở S4, P4 rẻ hơn P* 2.1%, ổn định qua 2 lần chạy. P* là MILP rolling dùng nhu cầu thật nhưng vẫn chỉ nhìn trước 7 ngày và bị giới hạn 3 giây (ở S4 chạm giới hạn 75%, gap 2.7%). Khi ngân sách bị ràng buộc, việc chỉ nhìn 7 ngày khiến P* chưa tối ưu toàn cục. Trong báo cáo, gọi P* là *"MILP rolling với thông tin hoàn hảo"*.

**Chất lượng giải MILP** (`m4_solver.csv`): S1/S3/S5 giải trung bình khoảng 1.8–1.9 giây, chạm giới hạn 17–20%, gap TB khoảng 1.0–1.2%. S2/S4/S6 khó hơn: chạm giới hạn 46–84%, gap TB 2.3–4.5%. Gap này là sai số của *từng lần giải trong rolling*. Chỉ quyết định ngày đầu được thực thi.

## 4. Độ nhạy theo p/h và f (S1, P4 so với P2, **1 seed**)

Tiết kiệm của P4 so với P2 (%):

| p/h \ f | 0.5 | 1 | 2 | 4 | 8 |
|---|---|---|---|---|---|
| 50 | 15.3 | 17.6 | 22.7 | 31.7 | 48.8 |
| 100 | 13.2 | 11.3 | 15.0 | 21.8 | 31.7 |
| 300 | 12.0 | 8.9 | 9.0 | 12.1 | 16.6 |
| 1000 | **−1.2** | 3.9 | 6.7 | 6.7 | 7.7 |
| 3000 | 2.1 | 1.5 | 10.8 | 1.8 | 1.2 |

- P4 tiết kiệm trong 24/25 ô. **Lợi thế giảm dần khi chi phí thiếu tiền tăng**: từ 15–49% ở p/h = 50 xuống còn khoảng 1–11% ở p/h = 3000. Lợi thế **tăng theo chi phí mỗi lượt f**, vì P4 chủ động bớt lượt, còn ROP thì không.
- **Cảnh báo:** ở p/h = 50 và f = 8, service của P4 chỉ còn **31.5%** (với f = 4 là 89.6%). Khi thiếu tiền rẻ hơn đi nạp, MILP "bỏ" phục vụ một cách hợp lý theo hàm chi phí. Vì vậy p/h phải phản ánh đúng chi phí uy tín thật, hoặc phải thêm ràng buộc service level tối thiểu.
- Hàng p/h = 3000 dao động mạnh giữa hai lần chạy (ví dụ ô f = 0.5: 16.5% → 2.1%). Với chỉ 1 seed, **các ô ở vùng p/h cao không đủ tin cậy để so sánh từng ô**; chỉ nên đọc xu hướng.

## 5. Trade-off service level và tiền nhàn rỗi (S1, 2 seed)

| q | P4 service % | P4 tiền nhàn rỗi | P4 chi phí | P3 service % | P3 tiền nhàn rỗi | P3 chi phí |
|---|---|---|---|---|---|---|
| 0.50 | 98.60 | 5 739 | 1 166 | 99.87 | 8 861 | 1 051 |
| 0.70 | 99.15 | 6 136 | 1 080 | 99.89 | 9 201 | 1 058 |
| 0.80 | 99.58 | 6 540 | 1 029 | 99.85 | 9 412 | 1 074 |
| **0.90** | 99.87 | 7 181 | **1 020** | 99.89 | 9 631 | 1 086 |
| 0.95 | 99.82 | 8 086 | 1 057 | 99.94 | 9 786 | 1 108 |

- P4 tạo ra một đường cong trade-off rõ ràng. **q = 0.9 cho chi phí thấp nhất**, khớp với `service_quantile` mặc định.
- P3 (ROP) gần như không phản ứng với q: mức S (phủ L + 4 ngày) đã tích lũy sẵn nhiều tiền.
- Ở q = 0.9, P4 đạt cùng service với P3 (99.87% so với 99.89%) trong khi giữ **ít hơn khoảng 2 450 mVND** tiền nhàn rỗi (−25%).

## 6. RQ3 — chất lượng dự báo → chất lượng quyết định (P4, S1, 3 seed)

| Nguồn dự báo | WAPE holdout % | Tổng chi phí (mean ± std) | Tiền nhàn rỗi TB | Lượt |
|---|---|---|---|---|
| Oracle | 0.00 | **902.1 ± 7.3** | 5 208 | 417 |
| XGBoost | 16.57 | 1 014.2 ± 16.5 | 7 255 | 455 |
| Random Forest | 16.71 | 1 007.4 ± 13.6 | 7 470 | 452 |
| Mean cùng thứ 8 tuần | 17.99 | 1 046.6 ± 22.6 | 8 340 | 466 |
| Ridge | 18.05 | 1 090.4 ± 23.8 | 9 323 | 486 |
| Seasonal Naive | 24.09 | 1 278.0 ± 62.4 | 10 613 | 538 |

- **Chi phí tăng gần như đơn điệu theo WAPE**: Spearman = 0.94 (0.90 khi bỏ oracle), Pearson = 0.84. Ngoại lệ duy nhất: XGBoost và RF đổi chỗ. Hai model này cách nhau 0.14 điểm WAPE và 7 mVND chi phí, nhỏ hơn độ lệch chuẩn giữa các seed (13–16). Ở lần chạy trước, thứ tự ngược lại và Spearman = 1.0. → *Khác biệt XGB/RF nằm trong nhiễu*.
- Đi từ Naive sang XGBoost/RF (−7.4 điểm WAPE) giảm chi phí khoảng **21%**. Đi tiếp đến dự báo hoàn hảo giảm thêm khoảng 11%.
- Cơ chế: dự báo kém → kịch bản residual rộng hơn → P90 tích lũy cao hơn → giữ nhiều tiền hơn (10 613 so với 7 255) và đi nhiều lượt hơn (538 so với 455).
- Ridge và mean cùng thứ có WAPE gần bằng nhau (18.05 và 17.99) nhưng chi phí chênh 4%. Ngoài WAPE, **phân phối sai số** (dùng để tạo kịch bản) cũng ảnh hưởng đến quyết định.

## 7. Rủi ro / ghi chú
1. **Notebook 04 đã tách thành 04a và 04b** để mỗi notebook chạy dưới 2 giờ trên Kaggle (ước tính 45–50 phút mỗi notebook). Hai notebook độc lập, đều chỉ cần output của notebook 03.
2. Độ nhạy chỉ dùng 1 seed và trade-off 2 seed, nên các ô gần 0% chưa đáng tin. Nếu có thời gian chạy Kaggle, có thể tăng `sensitivity_seeds` lên 3.
3. Kết luận nhạy với giả định chi phí (đặc biệt p/h). "P4 tốt hơn rõ rệt" đúng trong vùng p/h ≤ 300; với p/h ≥ 1000, lợi thế chỉ còn vài phần trăm.
4. Tất cả nằm trong mục "Giả định & Hạn chế": dữ liệu UK 1996–98, chi phí và sức chứa là tham số tự đặt, chỉ xét thiếu tiền mặt (không xét mệnh giá), không có VRP.

## Artifact
- `artifacts/`: `simulation_results_main.parquet` (150 lần mô phỏng × 70 ngày), `simulation_results_analysis.parquet` (92 lần), `simulation_logs_S1_seed42.parquet` (nhật ký từng ngày, cho dashboard), `operations_simulated.csv`, `allocation_day1_simulated.csv`
- `reports/figures/`: `m4_policy_comparison.png`, `m4_daily_cash_S1.png`, `m4_sensitivity_heatmaps.png`, `m4_tradeoff_rq3.png`
- `reports/tables/m4_*.csv` (14 bảng)
- Code: `src/optimization/{allocation,milp}.py`, `src/simulation/{ops_data,demand_paths,simulator,experiment}.py`; test: `tests/test_allocation.py`, `tests/test_simulation.py` (27/27 test pass)
