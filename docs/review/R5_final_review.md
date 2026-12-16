# R5 — Phản biện bản báo cáo cuối (trước khi nộp)

**Phạm vi:** báo cáo LaTeX `BaoCao_HocMay/` (tex + `thesis.pdf` 73 trang), 8 notebook Kaggle, `src/`, `reports/tables/*.csv`, `docs/KetQua_Kaggle.md`, log chạy Kaggle `kaggle_build/outputs/*/*.log`, slide môn học.
**Cách làm:** đọc toàn bộ tex và PDF, đối chiếu từng bảng với CSV bằng Python, đọc mã nguồn các bước then chốt, kiểm tra lại một số khẳng định toán học bằng tính toán thật (hạng ma trận thiết kế, λ_max). Mọi phát hiện dưới đây đều có bằng chứng trong file. Không sửa file nào khác ngoài file này.

Mức độ: **Nghiêm trọng** = số sai, khẳng định sai, rò rỉ, lỗi toán · **Trung bình** = lập luận yếu, không nhất quán, thiếu giải thích · **Nhỏ** = câu chữ, trình bày.

---

## 1. Tóm tắt đánh giá

**Điểm ước lượng: 8,0/10 ở trạng thái hiện tại. Có thể lên 8,5–9,0 nếu sửa nhóm "Ưu tiên 1" ở mục 6.**

**Điểm mạnh (đã vượt mức thường thấy ở BTL):**
- Quy trình chống rò rỉ chặt: tự điền khuyết chỉ bằng quá khứ, đặc trưng Direct có ngày ≤ t₀, có `assert` trong `stage_frames`/`holdout_frames` và trong simulator, 40 unit test đều đạt (đã chạy `pytest --collect-only`: 40 test).
- Kiểm định chéo theo thời gian 4 fold, đường cong xác thực, đường cong học, ba loại kiểm định có hiệu chỉnh Holm, ablation bằng huấn luyện lại, conformal so với Gaussian MLE, bài toán phân lớp phụ đủ độ đo, thiết kế 2×2 cho RQ3, nhật ký quyết định. Bao phủ gần đủ các bài của học phần.
- **Số liệu khớp rất tốt:** đã đối chiếu khoảng 300 con số trong báo cáo với CSV, chỉ phát hiện 6 giá trị lệch, đều lệch ở chữ số cuối (mục 3).
- Hầu hết điểm của R1–R4 đã được xử lý (xem cuối mục 1).

**Vì sao chưa đạt 9:**
1. **Kết luận chính của RQ2 bị thổi phồng vì chính sách đối chứng (ROP) dùng hệ số an toàn z không được tinh chỉnh.** Chính bảng trade-off của nhóm cho thấy: khi P3 dùng z ≈ 0,25 thì chỉ đắt hơn P4 khoảng 1,3–1,9%, và còn phục vụ tốt hơn P4. Con số "P4 rẻ hơn P3 8,9%" và cách tách đóng góp "1/3 từ dự báo, 2/3 từ tối ưu" do đó phụ thuộc vào một lựa chọn z bất lợi cho đối chứng. Ngoài ra câu giải thích ở chapter5.tex:189 mô tả sai cách chạy thí nghiệm.
2. **Hai lỗi diễn giải ở hồi quy logistic:** bảng tỷ số odds gán sai nhãn cho nhóm ngày trong tháng, và đoạn văn diễn giải ngược chiều hiệu ứng "trước Giáng sinh".
3. **Một khẳng định toán sai:** "ma trận XᵀX đã đủ điều kiện". Thực tế ma trận thiết kế tuyến tính có hạng 41/55, nên XᵀX suy biến.
4. Ablation chạy trên một cấu hình XGBoost khác mô hình cuối (có mã ATM, chưa tinh chỉnh), nhưng báo cáo không nói. Vài kết luận RQ1 chỉ dựa vào một fold.
5. **Sản phẩm nộp chưa đồng bộ:**
   - `thesis.pdf` cũ hơn `chapter5.tex`; bản PDF ở Mục 5.3 còn câu sai "giá trị biên (đối ngẫu)".
   - 8 notebook trong repo **không có output** (mọi ô code có `execution_count = None`). Giảng viên mở ra sẽ không thấy kết quả.

**Những điểm R1–R4 đã giải quyết:**
- R2-A1: dời lịch +1 ngày, kiểm chứng bằng CV.
- R2-A2: nhật ký quyết định.
- R2-B1: CV 4 fold.
- R2-C1: XGBoost dùng loss L1.
- R2-D1/D2/D3: sign-flip, Holm, DM với phương sai chia cho T.
- R2-E1/E2: ablation, đường cong học, chẩn đoán phần dư.
- R2-F1/F2: phân tích lỗi DL.
- R2-G1: thiết kế 2×2.
- R2-G2: một phần (RQ3 dùng 6 giây).
- R1: KNN, SVR, cây đơn, GD, MLE, Naive Bayes, logistic, K-Means có silhouette.
- R3: (T, E, P), chương lý thuyết, tài liệu tham khảo.

**Những điểm còn tồn đọng:**
- R2-G3: chỉ một đường nhu cầu và một mạng lưới.
- R2-G4: dùng một q cho mọi nguồn; nay mở rộng thành vấn đề z của ROP, xem N3.
- R2-C2: SARIMA bậc cố định, chỉ chạy trên 20 ATM.
- R2-C4: chọn tổ hợp XGB+LSTM thay vì XGB+TCN mà không có lý do.
- R2-A4: mô phỏng dùng giá trị đã điền làm "nhu cầu thật".
- **Bộ Q&A trong R3 §7 đã lỗi thời số liệu** (ví dụ RMSE 5,14; "21/25 tổ hợp"; "chưa dùng KNN/SVR"). Không được dùng lại; thay bằng mục 5 dưới đây.

---

## 2. Bảng lỗi theo mức độ

### 2.1 Nghiêm trọng (7)

| # | Vị trí | Vấn đề | Bằng chứng | Đề xuất sửa |
|---|---|---|---|---|
| N1 | chapter4.tex:495 (Bảng 4.12 – tỷ số odds) | Dòng **"Ngày 1–7 trong tháng – 0,78"** gán sai nhãn. | `models.py:31-33`: `pd.cut(day, [0,7,14,21,25,31])`, nên `dom_b=0` là ngày 1–7, `dom_b=1` là ngày 8–14, `dom_b=4` là ngày 26–31. Theo `m3d_logistic_odds_ratios.csv`, `dom_b=1` có OR = 0,781 (ngày 8–14), còn **`dom_b=0` (ngày 1–7) có OR = 1,114, tức là làm tăng** khả năng đột biến. Điều này khớp EDA: ngày 1 có mức 1,049 (`m1_day_of_month_profile.csv`). | Đổi thành "Ngày 8–14 trong tháng – 0,78". Có thể thêm vào cột "tăng": "Ngày 1–7 – 1,11". |
| N2 | chapter4.tex:482 | Diễn giải **ngược chiều**: "Giai đoạn ngay trước Giáng sinh … làm giảm khả năng này". | `prepare.py:51`: `days_to_christmas = clip(25/12 − ngày, 0, 30)`, các ngày xa lễ đều bằng 30. OR = 0,657 cho mỗi SD nghĩa là giá trị **càng nhỏ (càng gần Giáng sinh) thì odds càng cao**. Vậy ngay **trước** Giáng sinh khả năng đột biến **tăng**. Ngay **sau** Giáng sinh thì giảm: `days_since_christmas` có OR = 1,35, nên giá trị nhỏ (vừa qua lễ) ứng với odds thấp. | Viết lại: "Những ngày ngay trước Giáng sinh làm tăng mạnh khả năng đột biến (rút tiền mua sắm); những ngày lễ và ngay sau Giáng sinh làm giảm." Nên thêm lưu ý: OR của các biến one-hot và của `sdw_k` khó diễn giải (xem T12). |
| N3 | chapter5.tex:46–52; chapter6.tex:33–35 | **Chính sách đối chứng ROP (P2, P3) dùng z = 1,645 không được tinh chỉnh.** Trong khi đó q = 0,9 của P4 lại là mức có chi phí thấp nhất trên chính holdout. Vì vậy "P4 rẻ hơn P3 8,9%" và "tầng tối ưu đóng góp 8,9%" bị thổi phồng. | `nb04_cells.py:248-250` đặt `z = norm.ppf(q)` cho P3. `m4_tradeoff.csv` (S1, 2 seed 42–43) cho thấy z = 1,645 (q = 0,95) là mức **đắt nhất** của P3 (1 111,4). Với q = 0,6 (z ≈ 0,25), P3 tốn **1 031,99** với service **99,95%** và 4,0 ATM-ngày thiếu, so với P4 (q = 0,9) tốn 1 018,87 với service 99,81% và 17,5 ATM-ngày thiếu. Chênh lệch chỉ còn **1,3%**, hoặc 1,9% nếu so với P4 chạy chính trên cùng 2 seed (1 012,6; tính từ `m4_main_all_runs.csv`). | (a) Tinh chỉnh z (và `cover_days`) cho P2/P3 trên **giai đoạn kiểm tra** (mô phỏng trên test), rồi mới so trên holdout. Hoặc so **đường biên chi phí–service** của P3 và P4. (b) Nếu không kịp chạy lại: viết rõ trong 5.1 và Kết luận rằng "8,9% là so với ROP có z cố định 1,645; nếu tinh chỉnh z thì khoảng cách chỉ còn khoảng 1–2%, nằm trong nhiễu seed". Sửa lại câu "một phần ba / hai phần ba". (c) Ghi vào Phụ lục B. |
| N4 | chapter5.tex:189 | Khẳng định sai về cách chạy thí nghiệm: "P3 (ROP) gần như không phản ứng với q, vì ROP có hệ số an toàn z riêng". | Trong thí nghiệm trade-off, z của P3 **được đặt bằng Φ⁻¹(q)** (`nb04_cells.py:250`). Chi phí P3 cũng thay đổi rõ, từ 1 032,0 đến 1 111,4 (+7,7%), và tiền nhàn rỗi từ 8 913 đến 9 897 (`m4_tradeoff.csv`). Chỉ có service level là gần phẳng. | Viết lại: "Với P3, z = Φ⁻¹(q). Service gần như không đổi (99,77–99,95%) nhưng chi phí tăng theo z; z tốt nhất ≈ 0,25 (q = 0,6)." Câu này nối thẳng vào N3. |
| N5 | chapter4.tex:79; chapter2.tex:20–24 | Khẳng định toán sai: "ma trận XᵀX đã đủ điều kiện, nên phạt L2 gần như không thay đổi nghiệm". Công thức (2.2) (XᵀX)⁻¹Xᵀy được trình bày như thể luôn tồn tại. | Đã tính lại trên ma trận thiết kế của chính đề tài (`_design`, 56 802 dòng, 55 cột kể cả hệ số chặn): **hạng = 41**. Nguyên nhân là đa cộng tuyến chính xác: (i) one-hot đủ 7 thứ, 7 horizon, 5 nhóm ngày cùng hệ số chặn; (ii) `is_weekend` = thứ 7 + CN; (iii) `rmean_7` = trung bình `lag_o0..6` (sai khác 6,7e-16); (iv) `rmean_28/scale ≡ 1` (độ lệch chuẩn = 0). Vì vậy XᵀX suy biến. Code GD đã dùng `np.linalg.lstsq` (`nb03c_cells.py:60`), tức nghiệm chuẩn nhỏ nhất, chứ không dùng (XᵀX)⁻¹. | Sửa 4.2: "Ridge phẳng vì α ≤ 10⁴ rất nhỏ so với các trị riêng của XᵀX (cỡ n ≈ 4·10⁵), và vì phạt chỉ tác động lên hướng không gian rỗng, vốn không đổi dự báo." Sửa 2.1: thêm điều kiện "khi XᵀX khả nghịch; nếu không thì dùng giả nghịch đảo / lstsq; Ridge luôn khả nghịch với λ > 0". **Điểm cộng nên thêm:** λ_max(XᵀX/m) ≈ 8,94, nên ngưỡng phân kỳ 2/λ_max ≈ 0,22. Như vậy α = 0,3 phân kỳ và α = 0,03 hội tụ, khớp đúng lý thuyết ở 2.1 (đã kiểm chứng bằng tính toán). |
| N6 | chapter4.tex:444, 461; chapter5.tex:226–227, 257 | **6 giá trị sai ở chữ số cuối** (chi tiết ở mục 3). | Theo `m3d_classification_test.csv`: RF accuracy = 0,83645 (báo cáo ghi 0,837), recall = 0,72548 (ghi 0,726), và trong văn bản ghi "72,6%". Theo `m4_rq3.csv`: WAPE Ridge = 18,7048 (ghi 18,71); service của TB 8 tuần = 99,9048 (ghi 99,91, cả trong bảng lẫn câu ở dòng 257). | Sửa thành 0,836; 0,725; 72,5%; 18,70; 99,90. Tốt nhất là sinh bảng LaTeX tự động từ CSV (như đã làm với `KetQua_Kaggle.md`). |
| N7 | `thesis.pdf` (trang 49, Mục 5.3) và chapter5.tex | **PDF nộp cũ hơn mã nguồn tex.** `chapter5.tex` sửa lúc 21:24 ngày 08/12, `thesis.pdf` biên dịch lúc 00:17 cùng ngày. PDF Mục 5.3 còn câu "Giá trị biên **(đối ngẫu)** của nó là −0,03" và "tính theo tỷ lệ của nhu cầu trung bình". | MILP không có biến đối ngẫu. CSV `m4_budget_sweep.csv` tính giá trị biên bằng sai phân hữu hạn, và tex mới đã sửa đúng như vậy. | Biên dịch lại PDF và kiểm tra lại toàn bộ chương 5 trong PDF. |

### 2.2 Trung bình (13)

| # | Vị trí | Vấn đề | Bằng chứng | Đề xuất sửa |
|---|---|---|---|---|
| T1 | chapter4.tex:244–278 (Bảng 4.8) | Ablation chạy trên **cấu hình XGBoost khác mô hình cuối** mà không nói. | `nb03c_cells.py:27` dùng `XGB_DEFAULT` (mcw 50, lr 0,05, colsample 0,8), khác cấu hình đã tinh chỉnh (mcw 100, lr 0,1, colsample 0,6). Dòng 129 đặt `use_atm = gname != "no_atm_identity"`, tức mô hình "full" **có mã ATM**, trong khi mô hình cuối không có. Vì vậy CV của "full" là 19,14, khác 18,81 của mô hình cuối. Ngoài ra "no_atm_identity" bỏ **cả mã ATM lẫn one-hot cụm** (`drop_prefixes=("cluster_",)`), nhưng bảng chỉ ghi "Mã ATM". | Ghi rõ trong chú thích bảng: cấu hình nào, có mã ATM, nhóm "định danh" gồm mã ATM + cụm. Tốt hơn: chạy lại ablation với cấu hình cuối (khoảng 8×4 lần fit, chừng 10 phút). |
| T2 | chapter4.tex:258–275 | Một số kết luận RQ1 chỉ dựa vào **một fold**, hoặc thiết kế ablation không đo được điều đang kết luận. | Delta theo từng fold (tính từ `m3c_feature_ablation.csv`): (i) `no_atm_identity` = −1,37 / +0,07 / +0,31 / −0,05, nên "mã ATM làm quá khớp" đến **gần như hoàn toàn từ fold 1**. (ii) `no_christmas` = −0,15 ở fold 1: fold Giáng sinh duy nhất lại tốt hơn khi bỏ đặc trưng Giáng sinh, vì dữ liệu huấn luyện của fold 1 chưa có mùa Giáng sinh nào. CV **không thể** đo giá trị của đặc trưng Giáng sinh. (iii) `no_recent_lags` vẫn giữ `rmean_7/rstd_7/rmed_7` và `sdw_1 = lag_o{7−h}`, nên kết luận "các ngày gần nhất gần như không thêm thông tin" bị gây nhiễu (confounded). | Báo cáo delta theo từng fold (so ghép cặp). Đo đặc trưng Giáng sinh bằng ablation trên **backtest ở cửa sổ Giáng sinh** (lúc này mô hình đã thấy Giáng sinh 1996), ghi rõ là phân tích hậu kiểm. Viết lại kết luận về lag gần: "thông tin tuần gần nhất được mang qua rolling-7 và sdw_1". |
| T3 | chapter4.tex:185; chapter6.tex:11 | Overclaim: "XGBoost tốt hơn **mọi** mô hình còn lại có ý nghĩa thống kê". | Không đúng với TCN (p_Holm bootstrap 0,064; DM 0,164) và tổ hợp (0,060 / 0,144) (`m3b_bootstrap_wape.csv`, `m3b_diebold_mariano.csv`). | Đổi thành "tốt hơn mọi mô hình *của học phần*, mô hình cơ sở và mô hình thống kê; không khác TCN và tổ hợp có ý nghĩa". |
| T4 | chapter4.tex:382, 385; chapter6.tex:16 | Kết luận "TCN là mô hình tốt nhất ở điều kiện bình thường" dựa trên góc nhìn "ngày gốc sạch": góc nhìn này đặt ra **sau khi xem kết quả**, chỉ có **5/12 ngày gốc** (02/02–02/03/1998), và không có kiểm định nào. Chênh lệch chỉ 0,23 điểm (14,02 so với 14,25). | Định nghĩa góc nhìn ở `nb03b_cells.py:126`. Mục này không có trong Phụ lục B. | Ghi n = 5 ngày gốc, bỏ chữ "tốt nhất" (thay bằng "ngang"), và đưa vào nhật ký quyết định. |
| T5 | chapter3.tex:365; chapter5.tex:253–259 | Ở RQ3, phân phối sai số "own" được hiệu chỉnh trên **tập kiểm tra (có Giáng sinh)** rồi áp cho holdout mùa xuân. Những mô hình hỏng nặng nhất ở Giáng sinh và tháng 1 (LSTM, Naive, TB cùng thứ, Ridge) vì thế nhận dải rộng quá mức. Kết luận "chi phí thêm của LSTM đến từ phân phối sai số của nó" lẫn với chuyện **cửa sổ hiệu chỉnh không đại diện**. | Khối phần dư lấy từ `forecasts_backtest_daily.parquet`. LSTM sai 23,9–25,1% trong 3 tuần sau Giáng sinh (Bảng theo origin), nhưng trên holdout WAPE chỉ 17,76%. | Thêm một nhánh: phần dư hiệu chỉnh trên backtest **bỏ cửa sổ Giáng sinh**, hoặc trên 6 tuần cuối của backtest. Ít nhất phải nêu rõ yếu tố gây nhiễu này trong 5.4. |
| T6 | chapter5.tex:3, 151–153, 252; chapter6.tex:35 | Độ bất định của mô phỏng bị đánh giá thấp. (i) 5 seed chỉ thay tham số vận hành; đường nhu cầu và mạng 20 ATM giữ cố định (R2-G3 chưa sửa). (ii) Câu "chênh nhau chưa đến một độ lệch chuẩn" dùng SD không ghép cặp, trong khi các seed là chung. (iii) Độ nhạy chỉ chạy 1 seed, nhưng nhiều ô (2,69; 4,09; 4,17) nhỏ hơn SD ghép cặp 2,4% của S1, nên câu "24/25 tổ hợp" là quá mạnh. (iv) Lời giải bị cắt bởi giới hạn thời gian nên không tất định. | Cùng cấu hình P4, q = 0,9, seed 42–43: chạy chính cho 1 012,6, chạy trade-off cho 1 018,9 (`m4_main_all_runs.csv` so với `m4_tradeoff.csv`). | Báo cáo chênh lệch **ghép cặp** kèm CI. Lặp trên nhiều mạng 20 ATM (dự báo holdout đã có cho cả 111 ATM, không cần train lại). Viết "P4 rẻ hơn P2 ở 24/25 tổ hợp *với 1 seed*; ở khoảng 5 ô, chênh lệch nằm trong nhiễu". |
| T7 | chapter5.tex:188; appendix.tex:127 | Tầng quyết định được "chọn" trên holdout. q = 0,9 được xác nhận là tốt nhất **trên chính holdout**, nhưng điều này không có trong nhật ký quyết định. `budget_ratio` cũng chỉnh sau khi chạy thử trên holdout (đã ghi). | `m4_tradeoff.csv` chạy trên holdout S1. | Ghi q vào Phụ lục B. Tốt hơn là chọn q và z trên mô phỏng **giai đoạn kiểm tra**, rồi chỉ báo holdout một lần. |
| T8 | chapter4.tex:409, Hình 4.10; `KetQua_Kaggle.md` §2.6 | Thống kê phần dư (độ nhọn dư 6,62; độ lệch −0,45) được tính trên **tập kiểm tra** và chuẩn hóa theo **trung bình của tập kiểm tra**. Đây không phải phần dư validation chuẩn hóa theo s_{i,t₀} mà Gaussian MLE đã dùng. KetQua_Kaggle.md lại ghi nhầm là "validation". | `nb03c_cells.py:167-169` đọc `forecasts_backtest_daily.parquet` và chia cho `transform("mean")` của y_target. | Tính lại trên phần dư validation (cùng cách chuẩn hóa với MLE), hoặc ghi đúng nguồn: "phần dư trên tập kiểm tra, gồm Giáng sinh". Sửa nhãn trong KetQua. |
| T9 | `notebooks/kaggle/*.ipynb` | **Tám notebook không có output nào**: 0/111 ô code có output, `execution_count = None`. Bằng chứng chạy chỉ còn log stdout (`kaggle_build/outputs/*/*.log`). | Đã quét JSON của cả 8 file. Kaggle có ghi `__notebook__.ipynb` (theo log) nhưng file này không được kéo về. | Tải bản đã chạy (`kaggle kernels output`) và thay vào `notebooks/kaggle/`, hoặc nộp kèm HTML `__results__.html`. Giảng viên cần thấy output. |
| T10 | chapter4.tex:217–233 | Đường cong học dùng **cấu hình chưa tinh chỉnh** nhưng báo cáo không nói: cây độ sâu 12 (cấu hình chọn là 8), RF 100 cây với `max_samples` 0,3, `XGB_DEFAULT`, Ridge α = 1. | `nb03c_cells.py:89-93`. | Ghi cấu hình trong chú thích Hình 4.4, hoặc chạy lại với cấu hình đã chọn. |
| T11 | chapter2.tex:198; chapter3.tex:74–77 (Bảng 3.2) | Câu "Tập kiểm tra chỉ dùng **một lần**" mâu thuẫn với thực tế. Tập kiểm tra còn dùng để: hiệu chỉnh conformal và 300 kịch bản cho mô phỏng; chọn XGBoost cho P4; đổi phương pháp conformal sau khi xem backtest (Phụ lục B). | `build_notebooks.py:627` (`conf_bt`), `config simulation.residual_file`. | Bảng 3.2: thêm vai trò "hiệu chỉnh bất định cho tầng quyết định" cho tập kiểm tra. Sửa câu ở 2.7.1 thành "chỉ dùng một lần để báo cáo độ chính xác dự báo". |
| T12 | chapter3.tex:324–343; chapter4.tex:479–500; chapter2.tex:139 | Phần phân lớp có bốn điểm yếu. (i) Hồi quy logistic chạy trên thiết kế có đa cộng tuyến chính xác (bẫy biến giả, `is_weekend`), nên OR của biến giả là tương đối với nghiệm đã phạt, không có lớp tham chiếu. (ii) `sdw_k` nằm **trong định nghĩa nhãn** (ngưỡng = 1,3 × `sdw_mean_8`), nên OR < 1 của `sdw_5..7` là hệ quả cơ học. (iii) Dùng `LogisticRegression(C=1)` là ước lượng MAP (L2), không phải MLE như 2.6 viết. (iv) Siêu tham số các bộ phân lớp cố định, không chọn bằng CV (cây độ sâu 6, RF lá 20, SVM C = 1). Riêng ngưỡng 0,90 của GNB **nằm ở biên lưới** 0,02–0,90. | `spike.py:43-49, 75`. | Bỏ một biến giả mỗi nhóm hoặc ghi rõ cách đọc. Bỏ `sdw_*` khỏi bảng OR, hoặc giải thích. Sửa "MLE" thành "MLE có phạt L2 (MAP)". Thêm 1 câu về việc không tinh chỉnh. Mở rộng lưới ngưỡng tới 0,99. |
| T13 | Chương 2 (toàn chương) | Thiếu một số nội dung trọng tâm của slide. (i) **Lasso** (Slide2 tr. "LASSO: phạt L1 để tạo nghiệm thưa") không có, trong khi dữ liệu đa cộng tuyến nặng là chỗ rất hợp để minh họa Lasso. (ii) **Entropy/Gini, ID3/C4.5, cắt tỉa** (Slide6) không được nhắc, dù bộ phân lớp cây dùng Gini. (iii) SVM chỉ có 1 đoạn: không có lề cứng/mềm, đối ngẫu, vector hỗ trợ. | `course_materials/text/Slide2.txt:109`, `Slide6-RandomForest.txt:10,162`. | Thêm 2.1.4 Lasso (1 công thức, 1 câu kết nối với đa cộng tuyến; nếu được, chạy nhanh `LassoCV` theo thời gian). Thêm 3–4 dòng Gini/entropy cho cây phân lớp. Thêm vài dòng lề mềm và đối ngẫu cho SVM. |

### 2.3 Nhỏ (19)

| # | Vị trí | Vấn đề → Đề xuất |
|---|---|---|
| M1 | chapter4.tex:143 | "Xếp hạng giữ nguyên với MAE, RMSE và sMAPE" là sai. KNN tốt hơn TCN về RMSE (5,13 < 5,20) và sMAPE (20,57 < 21,54); LSTM tốt hơn cây về RMSE (5,80 < 5,82). "Độ lệch các mô hình tốt dưới 1%" cũng sai với TCN (1,46%). → Viết "gần như giữ nguyên". |
| M2 | chapter5.tex:197 | Câu gộp B = 0 với 25% B₀: "chỉ 5 ATM được nạp, thiếu 580,6". Với B = 0 thì không ATM nào được nạp và lượng thiếu là 1 685,5 (`m4_budget_sweep.csv`). → Tách thành hai ý. |
| M3 | chapter4.tex:439 | Ô accuracy 0,858 của "lớp đa số" được in đậm như thể cao nhất, trong khi cây quyết định đạt 0,874. Câu ở dòng 457 cũng bỏ qua GNB (0,845). → Bỏ in đậm, hoặc in đậm 0,874. |
| M4 | chapter2.tex:77 | "giảm ρ … giảm phương sai mà **không làm tăng độ chệch**" là không chính xác: giảm `max_features` có thể làm tăng độ chệch của từng cây (ISL/ESL). → "tăng độ chệch rất ít". |
| M5 | chapter2.tex:15–47 | Ký hiệu chưa chặt. ŷ = θ₀ + θᵀx nhưng ∇J = Xᵀ(Xθ − y) ngầm dùng X có cột 1. Nghiệm Ridge (XᵀX + λI)⁻¹ phạt cả θ₀, trong khi code không phạt. σ² ở dòng 47 chưa được định nghĩa. → Ghi rõ X đã thêm cột 1 và I' = diag(0, 1, …, 1). |
| M6 | chapter2.tex:263 | ROP dùng ký hiệu c (số ngày phủ) chưa định nghĩa; config là `rop_cover_days = 4`. → Định nghĩa c = 4 và thêm vào bảng ký hiệu. |
| M7 | frontmatter.tex:73–85 | Bảng ký hiệu thiếu j, A_ij, o_ij, τ_i, V_max, M_ik, D^eff, c, T. Ký hiệu trùng nghĩa: B (ngân sách / số lần bootstrap / số cây RF), k (KNN, K-Means, kỳ đặt hàng, độ trễ), y (nhãn / biến nhị phân), T (tầm MILP / số ngày DM / số lá T_m). Dòng 83 ghi p tính "trên mỗi mVND·ngày" là sai: p tính trên mỗi mVND. → Bổ sung bảng và đổi tên (ví dụ R cho số lần bootstrap, n_tree cho số cây). |
| M8 | chapter3.tex:120 so với 166 | Văn bản nói "mọi phân tích chỉ dùng train + validation", nhưng Hình 3.4 vẽ toàn bộ 791 ngày (`build_notebooks.py:103` truyền `df` đầy đủ), kể cả Giáng sinh 1997 của tập kiểm tra. Bảng 3.1 (CV, mean, max) cũng tính trên toàn bộ dữ liệu. → Ghi "trừ Hình 3.4 và Bảng 3.1, chỉ mô tả". |
| M9 | chapter3.tex:226 so với chapter4.tex:79 | Một chỗ ghi "khoảng 40 đặc trưng", chỗ khác ghi "khoảng 50". Thực tế là 38 đặc trưng cho mô hình cây và 54 cột cho thiết kế tuyến tính (one-hot). Ngoài ra `rmean_28/scale ≡ 1` là **đặc trưng hằng**. → Giải thích hai con số và bỏ `rmean_28`. |
| M10 | chapter1.tex:59 | Hình 1.1 ghi "10 mô hình hồi quy": số lượng không khớp bảng 3.3 (9 mô hình học + 2 mô hình cơ sở + 2 mô hình thống kê). → Ghi đúng số. |
| M11 | chapter4.tex:153–156 (Hình 4.2) | Ba biểu đồ con quá nhỏ, chú thích (legend) không đọc được, có các đường trùng (`xgb_conformal`, `xgb_gauss_mle`, `xgboost`). → Tách hình hoặc tăng kích thước. |
| M12 | PDF tr. 29, 30, 34 | Nửa trang trống do bảng/hình đặt `[H]`. → Dùng `[htbp]` hoặc sắp lại đoạn văn. |
| M13 | contribution.tex:98–113 | Bảng phân công có `\label` nhưng không có `\caption`; trang phân công được đánh số trang "1" của phần chính. → Thêm caption và đưa vào `\frontmatter`. |
| M14 | chapter4.tex:167–178, 352–361 | CI bootstrap chưa hiệu chỉnh nhưng p đã qua Holm. Ví dụ CI của TCN–XGB là [+0,11; +4,24], không chứa 0, nhưng kết luận là "không khác biệt". → Ghi chú "CI chưa hiệu chỉnh đa so sánh". |
| M15 | references.tex:59–60; chapter2.tex:203 | Bergmeir & Benítez (2012) thực ra ủng hộ CV dạng khối, và cho thấy CV chuẩn vẫn dùng được trong một số trường hợp. Trích bài này cho câu "K-fold gây rò rỉ, quá lạc quan" là chưa sát. Còn thiếu trích dẫn cho: Mitchell (1997), Newey–West (1987), Harvey–Leybourne–Newbold (1997), STL (Cleveland 1990), Hyndman & Athanasopoulos (SARIMA/ETS), Rousseeuw (1987, silhouette), cuộc thi NN5 (Crone). → Bổ sung. |
| M16 | Code: `models.py:161`, `milp.py:10`, `config/simulation.yaml`, `nb03b_cells.py:54-55,73,79` | Docstring và comment cũ hoặc gây hiểu nhầm. (i) XGB "reg:squarederror" trong khi thực tế dùng L1. (ii) big-M "r ≤ K y" trong khi code dùng M chặt. (iii) Config imputation ghi "y[t−7]". (iv) Còn các khóa config chết: `xgb_grid`, `ridge_alphas`, `rf_grid`, `ridge_alpha_final`, `xgb_learning_rate`. (v) Notebook 03b in "refit 30 epochs x 3 seeds (median)", trong khi code thực tế dùng epoch tốt nhất của từng seed (`deep.py:262-266`). → Dọn lại. |
| M17 | `tuning.py:38` và `models.py:65-66` | "WAPE huấn luyện" của SVR không hoàn toàn là trong mẫu. Hai phép `DataFrame.sample` cùng seed lấy cùng một hoán vị, nên 15 000/20 000 dòng dùng để đánh giá nằm trong mẫu fit, 5 000 dòng còn lại thì không. Với KNN thì cả 20 000 dòng đều nằm trong mẫu 60 000, nên mới ra đúng 0. → Đánh giá trên chính mẫu fit. |
| M18 | `requirements.txt` | Phiên bản chỉ ghi dạng khoảng, chưa ghim; báo cáo không ghi phiên bản thực tế trên Kaggle (python 3.13, sklearn 1.6.1, xgboost 3.4.1, statsmodels 0.15.0, torch 2.11). → Thêm vào Phụ lục C. Không ghi cấu hình RF cuối (200 cây, `max_samples` 0,3) và cấu hình RF lúc CV (100 cây, 0,2), cửa sổ SARIMA 364 ngày, giới hạn sức chứa 400–2 500. |
| M19 | Toàn báo cáo | Thuật ngữ: "tổ hợp" vừa chỉ ensemble vừa chỉ tổ hợp tham số; còn sót từ tiếng Anh (backtest, holdout, seed, gap, dashboard). Bảng viết tắt thiếu CART, HLN, STL, SARIMA, MAPE, sMAPE, MAP, VRP. → Dùng "mô hình kết hợp" cho ensemble và bổ sung bảng viết tắt. |

---

## 3. Kiểm tra số liệu (báo cáo so với nguồn)

Đã đối chiếu bằng Python với `reports/tables/*.csv`, có làm tròn theo quy tắc thông thường. ✓ = khớp, ✗ = lệch.

### 3.1 Chương 3 — dữ liệu

| Mục | Báo cáo | Nguồn | Khớp |
|---|---|---|---|
| Quy mô, ngày | 111 × 791; 19/03/1996–18/05/1998 | `m1_dataset_facts.csv` | ✓ |
| Trung bình / lớn nhất | 18,45 / 95,96 | 18,4455 / 95,9627 | ✓ |
| Tỷ lệ khuyết / số 0 / số ô điền | 1,91% / 419 / 2 096 | 0,01910 / 419 / 2 096 | ✓ |
| CV chuỗi / mean chuỗi | 0,28–0,60 / 7,8–38,6 | [0,28…0,60] / [7,81…38,62] | ✓ |
| Các tập: số ngày | 581 / 56 / 84 / 70 | `m1_splits.csv` | ✓ |
| Fold CV | 26/11/96–20/01/97 … | `config cv_folds`; ngày 252/371/490/581 tính lại khớp | ✓ |
| Dời lịch | 19,06 → 18,86; các fold 31,96/16,11/13,25/14,93 → 31,00/15,93/13,26/15,25 | `m3c_date_offset_check.csv` | ✓ |
| Hệ số theo thứ (T2…CN, mean/SD) | 0,85…0,71 / 0,31…0,27 | `m1_day_of_week_profile.csv` | ✓ |
| STL | 0,887 / 0,397 | `m1_stl_strength.csv` | ✓ |
| Ngày 27–30, ngày 31, ngày 9 | 1,06–1,08 / 1,19 / 0,91 | 1,061–1,079 / 1,194 / 0,905 | ✓ |
| Lễ / trước lễ | 0,78 / 1,18 | 0,784 / 1,179 | ✓ |
| Tương quan thô / sai phân bậc 7 | 0,62 / 0,21 | 0,621 / 0,211 | ✓ |
| 40 test | 40 | `pytest --collect-only` = 40 | ✓ |
| B₀; nhu cầu TB holdout | 4 419; 3 806 | log 04a | ✓ |
| p/c_h ≈ 300 | 0,05/0,000164 = 305 | config | ✓ |

### 3.2 Chương 4 — dự báo và phân lớp

| Bảng / câu | Báo cáo | Nguồn | Khớp |
|---|---|---|---|
| Bảng 4.2 siêu tham số (6 dòng) | 18,81±6,93; 19,06±6,99; 19,37±6,41; 19,89±6,60; 20,98±7,06; 21,49±10,52 | `m3_xgb_tuning`, `m3_rf_tuning`, `m3_validation_curve_*` | ✓ |
| WAPE theo fold, XGB tốt nhất | 30,70; 15,95; 13,26; 15,34 | `m3_xgb_tuning.csv` fold_1..4 | ✓ |
| Văn bản về đường cong xác thực (DT, KNN, SVR, Ridge) | 18,07→12,22; 21,69/20,98/23,02; 21,09/20,05/19,89; 13,66→8,63; 21,49→25,19; 19,40→19,37 | CSV tương ứng | ✓ |
| Bảng 4.3 WAPE (14 mô hình × 4 góc nhìn) | toàn bộ | `m3b_wape_summary.csv` | ✓ (56/56) |
| Bảng 4.4 đủ độ đo (12 × 5) | toàn bộ | `m3_backtest_overall.csv`, `m3b_backtest_overall.csv` | ✓ (60/60) |
| Theo tầm dự báo | XGB 15,91→16,33; RF 16,57→16,95 | `m3b_backtest_by_horizon` / KetQua | ✓ |
| Theo origin 22/12 (mạng 20) | XGB 27,4; Ridge 51,5; Naive 104,8; SARIMA ~84; ETS ~90 | 27,39; 51,52; 104,83; 83,63; 90,14 | ✓ |
| Ridge–XGB chênh 5,7 → 3,6 | 5,7 / 3,6 | 5,73 / 3,61 | ✓ |
| Bảng 4.5 kiểm định (8 × 6) | toàn bộ | `m3_bootstrap_wape.csv`, `m3_diebold_mariano.csv` | ✓ |
| SARIMA/ETS p_Holm | 0,041 | 0,0411 | ✓ |
| Bảng 4.6 chẩn đoán khớp | toàn bộ | `m3_fit_diagnosis.csv` | ✓ |
| Đường cong học | 14,96→15,17; 2,8; 5,1; 15,44 / 17,45 | `m3c_learning_curves.csv` | ✓ |
| Bảng 4.8 ablation + SHAP | +0,34/+0,24/+0,24/+0,05/+0,03/+0,02/−0,26; 8,5/51,5/19,6/7,6/2,2; thứ 8,2 | `m3c_feature_ablation.csv`, `m3_shap_by_group.csv` | ✓ (đúng số; nhưng xem T1, T2) |
| Bảng 4.9 GD | 15,80; 20,62; 0,168; 0,0025; 3,6e89; 1,1e87 | `m3c_gradient_descent.csv` | ✓ |
| K-Means | 0,204 (k=3); 0,142 (k=4); cụm 2,3% | `m3c_kmeans_k.csv`; 0,78+0,63+0,58+0,27 | ✓ |
| DL: epoch, L1, thời gian | 30–39 / 33–57; 0,160 / 0,151; 30–72 s | `m3b_dl_tuning.csv` (0,1598–0,1611; 0,1507–0,1515) | ✓ |
| Bảng 4.10 kiểm định DL (6 × 4) | toàn bộ | `m3b_bootstrap_wape.csv`, `m3b_diebold_mariano.csv` (weekly) | ✓ |
| Phân tích DL theo origin | 41,1/40,9/27,4; 23,9–25,1; 11,5–14,2; 14,4–18,2; 14,02/14,18/14,25/14,33/14,77 | `m3b_backtest_by_origin_network.csv`, `m3b_wape_summary.csv` | ✓ |
| Bảng 4.11 phân vị (5 × 5) | toàn bộ | `m3_quantile_overall.csv` | ✓ |
| Phần dư | 6,62 / −0,45 | `m3c_residual_stats.csv` | ✓ số khớp; sai nguồn (T8) |
| Tỷ lệ lớp dương | 9,83 / 10,81 / 14,19% | `m3d_class_balance.csv` | ✓ |
| Bảng 4.12 – logistic, GNB, SVM, DT, lớp đa số | toàn bộ | `m3d_classification_test.csv` | ✓ |
| **Bảng 4.12 – RF accuracy** | **0,837** | **0,83645 → 0,836** | ✗ |
| **Bảng 4.12 – RF recall** | **0,726** | **0,72548 → 0,725** | ✗ |
| **Văn bản dòng 461 "72,6%"** | **72,6%** | **72,5%** | ✗ |
| Ngưỡng | 0,18/0,90/0,12/0,22/0,18; Bayes 0,167 | `m3d_thresholds_validation.csv` | ✓ |
| Bảng tỷ số odds – các giá trị | 1,49/1,35/1,35/1,33/1,20; 0,66/0,75/0,78/0,79/0,82 | `m3d_logistic_odds_ratios.csv` | ✓ số khớp, **✗ nhãn "Ngày 1–7"** (N1) |

### 3.3 Chương 5 — vận hành

| Bảng / câu | Báo cáo | Nguồn | Khớp |
|---|---|---|---|
| Bảng 5.1 chi phí (6 × 5) | toàn bộ | `m4_main_means.csv` | ✓ (30/30) |
| Bảng 5.2 service + tiết kiệm (6 × 5) | toàn bộ (S5 9,1: tính lại được 9,054) | `m4_main_mean_std.csv`, `m4_savings.csv` | ✓ |
| P2→P3 4,6%; P3→P4 8,9% | 4,6 / 8,9 | 1 − 1 099,4/1 152,1 = 4,57; 8,88 | ✓ số; xem N3 |
| Bảng 5.3 cơ cấu S1 | toàn bộ; 89%; 28%; 14,0 so với 9,2; ×24 | `KetQua` §4; 894,8/1 000,5; 1 − 7 289/10 182; 572,9/23,6 = 24,3 | ✓ |
| P4 so với P* ở S4 | 2,4 ± 0,9% | −2,38 ± 0,93 | ✓ |
| Bảng 5.4 solver (6 × 6) | toàn bộ | `m4_solver.csv` | ✓ |
| Bảng 5.5 độ nhạy (25 ô), 26,0% | toàn bộ | `m4_sensitivity_saving_vs_P2.csv`, `..._P4_service.csv` | ✓ |
| Bảng 5.6 trade-off (6 × 7) | toàn bộ; 26% | `m4_tradeoff.csv`; 1 − 7 214/9 765 = 26,1 | ✓ số; ✗ diễn giải (N4) |
| Mục 5.3 phân bổ một kỳ | 4 419; 1 105; 5 ATM; 580,6; −0,03; 2 210; 12 ATM; 1 685,5; 38%; 3 093; 3 806 | `m4_budget_sweep.csv`, log 04a | ✓ (tex); PDF cũ (N7) |
| Bảng 5.7 RQ3 – chi phí ± SD, ATM-ngày thiếu, phần dư chung | toàn bộ | `m4_rq3.csv`, `m4_rq3_shared.csv` | ✓ |
| **Bảng 5.7 – WAPE Ridge** | **18,71** | **18,7048 → 18,70** | ✗ |
| **Bảng 5.7 + dòng 257 – service TB 8 tuần (own)** | **99,91** | **99,9048 → 99,90** | ✗ (2 chỗ) |
| RQ3 văn bản | Spearman 1,00; Pearson 0,95; 11,3%; 10,3%; 114 (10,2%); 128; 0,83; 1 001,6–1 011,4; 99,55 | `m4_rq3_correlation.csv`, tính lại | ✓ |

### 3.4 Chương 6 và các phần khác

| Mục | Báo cáo | Nguồn | Khớp |
|---|---|---|---|
| Chương 6: 21,8; 18,0–19,8; 16,6; 16,10; 29,0–30,7; 18,01; 14,02; 0,654; 0,73; 13,1%; 24/25; Spearman 1,00 | — | như trên | ✓ |
| "1/3 từ dự báo" | 4,6/13,1 = 35% | ✓ số học; ✗ về phương pháp (N3) |
| Bảng 4.1 thời gian chạy | 1/1/92/15/18/10/41/78 phút | log: 0,5/0,8/91,5/14,9/17,6/8,8/39,7/77,4 | ✓ (xấp xỉ) |
| Trích dẫn | 21 `\cite` ↔ 21 `\bibitem` | đếm bằng grep | ✓ (không thừa, không thiếu) |
| Tham chiếu "??" trong PDF | — | quét text PDF | ✓ không có |

**Tổng kết mục 3:** khoảng 300 con số đã kiểm, **6 giá trị sai** (N6), tất cả lệch ở chữ số cuối. Ngoài ra có **1 nhãn sai** (N1) và **1 đoạn PDF cũ** (N7).

---

## 4. Notebook

| Tiêu chí | Kết quả |
|---|---|
| Có output không? | **Không.** Cả 8 file trong `notebooks/kaggle/` (và bản sao giống hệt trong `kaggle_build/kernels/`) đều không có output: 111 ô code, `execution_count = None`. Đây là T9 và phải sửa trước khi nộp. |
| Chạy theo thứ tự? | Có. Log Kaggle cho thấy 01 → 02 → 03 → 03b/03c/03d → 04a → 04b đều kết thúc với "elapsed …", không có traceback. Mỗi notebook tự chạy pytest ở đầu (9/14/15/6/40/40 test đạt). |
| Cảnh báo trong output | Chỉ có cảnh báo môi trường (debugger frozen modules; `SyntaxWarning` của mistune/nbconvert), không liên quan đến mã nhóm. Không có `ConvergenceWarning` hay fallback của solver (`milp_failed_solves = 0` ở cả 150 lượt chạy). |
| Seed / tái lập | Seed 42 ở mọi nơi; mô phỏng dùng seed 42–46. **Không tất định hoàn toàn** vì MILP bị cắt theo thời gian thực (wall-clock): cùng một cấu hình cho 1 012,6 ở lần này và 1 018,9 ở lần khác (T6). Nên ghi "kết quả MILP có thể dao động khoảng ±1% theo máy". |
| Số gõ tay | Không thấy số kết quả nào bị gõ tay trong notebook. Hằng số cố định cho góc nhìn "origin sạch" (`1998-02-01`) và `XGB_DEFAULT` cho 03c đều là lựa chọn thiết kế; nên công khai (T1, T4, T10). |
| Mã chết, comment cũ | Xem M16: docstring XGB/MILP, các khóa config chết, thông báo "median epoch" ở 03b. Biến `ridge_alphas` và `xgb_grid` trong config không còn được dùng. |
| Kết luận notebook so với báo cáo | Khớp, trừ ba điểm: (i) 03c ablation/learning curve dùng cấu hình khác mô hình cuối (T1, T10); (ii) phần dư trong 03c lấy từ tập kiểm tra (T8); (iii) 04b trade-off cho z của P3 thay đổi theo q, trong khi báo cáo nói ngược lại (N4). |
| Thời gian chạy | Khớp Bảng 4.1. |

---

## 5. Câu hỏi bảo vệ dự kiến và gợi ý trả lời

| # | Câu hỏi (thầy có thể hỏi) | Gợi ý trả lời (số đã cập nhật) |
|---|---|---|
| Q1 | "P4 rẻ hơn ROP 13,1%. Nhưng z = 1,645 của ROP có được tinh chỉnh không?" (**điểm yếu nhất, gần như chắc chắn bị hỏi**) | Thừa nhận thẳng. z không được tinh chỉnh. Bảng trade-off cho thấy P3 với z ≈ 0,25 chỉ đắt hơn P4 khoảng 1,3–1,9%, và còn có service cao hơn. Lợi thế lớn và vững của P4 là **giảm khoảng 28% tiền nhàn rỗi và khoảng 9% số lượt** ở cùng mức service, trong khi phần tiết kiệm chi phí phụ thuộc cấu hình đối chứng. Tốt nhất là đã chạy lại với z tinh chỉnh trên giai đoạn kiểm tra trước buổi bảo vệ. |
| Q2 | "Bảng odds ghi ngày 1–7 làm giảm đột biến, nhưng EDA lại cho thấy đầu tháng cao. Mâu thuẫn?" | Nhãn bị gán nhầm: giá trị 0,78 là của ngày 8–14. Ngày 1–7 có OR 1,11. (Phải sửa trước, xem N1.) |
| Q3 | "Vì sao Ridge phẳng theo α? XᵀX có khả nghịch không?" | Không khả nghịch: hạng 41/55 do bẫy biến giả, `is_weekend`, `rmean_7` là tổ hợp tuyến tính của lag, `rmean_28/scale ≡ 1`. Nghiệm đóng lấy bằng lstsq (giả nghịch đảo). α ≤ 10⁴ quá nhỏ so với các trị riêng cỡ n, nên đường cong phẳng. Ridge với λ > 0 thì luôn khả nghịch. |
| Q4 | "Tốc độ học 0,3 phân kỳ, có dự đoán trước được không?" | Có. λ_max(XᵀX/m) ≈ 8,94, nên ngưỡng ổn định 2/λ_max ≈ 0,22. Vậy α = 0,3 > 0,22 phân kỳ, α = 0,03 hội tụ (nên đưa con số này vào báo cáo). |
| Q5 | "Không dùng K-fold vì sao? CV của nhóm có rò rỉ qua ranh giới fold không?" | Dùng cửa sổ mở rộng. Dòng huấn luyện của mỗi fold có **ngày mục tiêu** < ngày đầu fold (`tuning.py:24`). Origin đầu tiên của fold là ngày cuối trước fold, nên đặc trưng chỉ dùng dữ liệu ≤ t₀. Không có rò rỉ nhãn. |
| Q6 | "Kiểm tra trên 12 ngày gốc có đủ không? Holm làm gì?" | 3 kiểm định bổ sung nhau. Sign-flip chính xác trên 2¹² hoán vị có p nhỏ nhất 2/4096 ≈ 0,0005. Bootstrap B = 2000 có p nhỏ nhất 2/2001 ≈ 0,001, nhân hệ số Holm 8 thành 0,008. Holm kiểm soát FWER. Với RF, ΔWAPE = −0,51 có ý nghĩa nhưng không có ý nghĩa thực tế. |
| Q7 | "XGBoost có thật tốt hơn mọi mô hình?" | Không. Nó không khác TCN (p_Holm 0,064) và tổ hợp (0,060). Chỉ tốt hơn có ý nghĩa so với các mô hình của học phần, mô hình cơ sở, SARIMA và ETS. |
| Q8 | "Ablation nói mã ATM gây quá khớp. Chắc không?" | Chênh −0,26 đến gần như hoàn toàn từ fold Giáng sinh (−1,37). Ở fold 2 và 3, bỏ mã ATM lại làm tệ hơn chút. Nên đọc là xu hướng; mô hình cuối không dùng mã ATM vì CV chọn như vậy. Ablation chạy trên cấu hình có mã ATM, không phải mô hình cuối. |
| Q9 | "Đặc trưng Giáng sinh có giúp không, khi ablation chỉ +0,03?" | CV không đo được: fold 1 chưa có Giáng sinh trong dữ liệu huấn luyện, các fold khác không có Giáng sinh. Bằng chứng nằm ở backtest: tuần 22/12, XGB 27,4% so với Ridge 51,5% và Naive 104,8%. |
| Q10 | "Conformal đảm bảo độ phủ không? Vì sao chỉ 0,876?" | Chỉ đảm bảo khi dữ liệu hoán đổi được. Giáng sinh vi phạm điều này; khi bỏ Giáng sinh, độ phủ là 0,896/0,797. Hiệu chỉnh trên validation với mô hình chỉ train trên tập huấn luyện, nên phần dư là ngoài mẫu. |
| Q11 | "Gaussian MLE vì sao quá rộng ở P80/P90 mà P50 lại thấp?" | Đuôi dày (độ nhọn dư 6,6) làm σ̂ phình to. Độ lệch âm làm trung bình nhỏ hơn trung vị, nên P50 phủ dưới 0,5. Nên nói thêm: thống kê này tính trên phần dư tập kiểm tra. |
| Q12 | "Accuracy 85,8% của lớp đa số. Nên chọn độ đo nào? Ngưỡng 0,167 từ đâu?" | PR-AUC (mức cơ sở là 0,142), Recall/F1. τ* = c_FP/(c_FP + c_FN) = 1/6. Ngưỡng tìm trên validation của LR/RF là 0,18, sát 1/6. Tỷ lệ dương thay đổi (10,8% → 14,2%), nên ngưỡng có thể lệch. |
| Q13 | "Naive Bayes giả định gì? Vì sao Brier tệ nhất?" | Các đặc trưng độc lập có điều kiện theo lớp. Các lag tương quan mạnh, nên cùng một bằng chứng bị nhân nhiều lần, đẩy xác suất về 0 hoặc 1. Brier 0,176; ngưỡng 0,90 nằm ở biên lưới. |
| Q14 | "Mọi số chi phí là do nhóm tự đặt?" | Đúng, đó là mô phỏng (mVND mô phỏng). Đã chạy độ nhạy 5 × 5 (1 seed). Khi p/c_h = 50 và f = 8, service chỉ còn 26%, nên cần ràng buộc service tối thiểu. Kết luận định tính đứng được; con số % chỉ để minh họa. |
| Q15 | "5 seed có phản ánh độ bất định thật không?" | Chỉ phản ánh tham số vận hành. Đường nhu cầu và mạng lưới giữ cố định. Thêm nhiễu do giới hạn thời gian của solver (khoảng ±1%). Đây là hạn chế đã biết. |
| Q16 | "Holdout có bị dùng để chọn gì không?" | Có, và đã ghi: `budget_ratio = 1,25`. q = 0,9 được xác nhận là tốt nhất trên holdout (phải bổ sung vào Phụ lục B). Tập kiểm tra cũng dùng để hiệu chỉnh kịch bản cho mô phỏng. |
| Q17 | "TCN tốt nhất ở điều kiện bình thường?" | Chỉ trên 5 ngày gốc sau 01/02/1998, chênh 0,23 điểm, không có kiểm định. Đúng ra phải nói "ngang XGBoost". |
| Q18 | "Recursive và Direct, nhóm có so sánh trực tiếp không?" | Không. Chỉ có bằng chứng gián tiếp: WAPE gần phẳng theo h (15,91 → 16,33). Nêu đây là hạn chế. |
| Q19 | "Lasso đâu? Entropy/Gini của cây?" | Hiện báo cáo chưa có (T13). Nên bổ sung trước buổi bảo vệ, hoặc trả lời: Lasso phù hợp để chọn đặc trưng khi đa cộng tuyến; cây phân lớp dùng Gini (sklearn mặc định). |
| Q20 | "Notebook đâu, output đâu?" | Phải có bản đã chạy (T9). |

---

## 6. Danh sách việc cần sửa, theo ưu tiên

**Ưu tiên 1 — bắt buộc trước khi nộp (khoảng 3–4 giờ, không cần chạy lại Kaggle):**
1. **N1, N2:** sửa nhãn "Ngày 1–7" thành "Ngày 8–14" và viết lại câu diễn giải Giáng sinh (chapter4.tex:482, 495).
2. **N4 + N3 (phần văn bản):** viết lại chapter5.tex:189 (z = Φ⁻¹(q)). Thêm một đoạn công khai về z của ROP ở 5.1, 5.2 và chapter6.tex:34: "nếu tinh chỉnh z, chênh lệch với P3 chỉ khoảng 1–2%; lợi thế bền vững là ít tiền nhàn rỗi và ít lượt hơn". Thêm vào Phụ lục B (q = 0,9 và z).
3. **N5:** sửa chapter4.tex:79 và chapter2.tex (điều kiện khả nghịch, lstsq). Thêm λ_max ≈ 8,94 → 2/λ_max ≈ 0,22 vào 4.6.1.
4. **N6:** sửa 0,837 → 0,836; 0,726 → 0,725; 72,6% → 72,5%; 18,71 → 18,70; 99,91 → 99,90 (2 chỗ).
5. **T3, T4:** bỏ chữ "mọi mô hình" và "tốt nhất" (chapter4.tex:185, 382–385; chapter6.tex:11, 16).
6. **T1, T10:** thêm vào chú thích Bảng 4.8 và Hình 4.4 cấu hình thực tế (có mã ATM; `XGB_DEFAULT`; cây độ sâu 12).
7. **T8, T11:** ghi đúng nguồn phần dư (tập kiểm tra). Thêm vai trò "hiệu chỉnh cho mô phỏng" của tập kiểm tra vào Bảng 3.2.
8. **N7, T9:** biên dịch lại `thesis.pdf`; tải notebook đã chạy từ Kaggle (`__notebook__.ipynb` hoặc HTML) và thay vào `notebooks/kaggle/`.

**Ưu tiên 2 — nên làm (khoảng 0,5–1 ngày, có chạy lại một phần):**
9. **N3 (thực nghiệm):** tinh chỉnh z (và `cover_days`) của P2/P3 bằng mô phỏng trên **giai đoạn kiểm tra**, rồi chạy lại S1–S6 trên holdout. Hoặc vẽ đường biên chi phí–service cho P2, P3, P4.
10. **T2:** báo cáo delta ablation theo từng fold. Ablation Giáng sinh trên backtest. Viết lại kết luận về lag gần.
11. **T5:** thêm nhánh RQ3 với phần dư hiệu chỉnh trên backtest bỏ Giáng sinh.
12. **T6:** báo cáo chênh lệch ghép cặp kèm CI. Nếu kịp, lặp lại trên 5–10 mạng 20 ATM khác nhau.
13. **T12, T13:** sửa diễn giải logistic (MAP; bỏ `sdw_*`, hoặc giải thích). Thêm Lasso (lý thuyết + `LassoCV` theo thời gian nếu kịp), Gini/entropy, vài dòng về SVM lề mềm/đối ngẫu.

**Ưu tiên 3 — trình bày (khoảng 1–2 giờ):**
14. M1–M19: sửa câu "xếp hạng giữ nguyên"; câu gộp B = 0; in đậm ở bảng phân lớp; ký hiệu trùng nghĩa và bảng ký hiệu; caption bảng phân công; trang trống do `[H]`; Hình 4.2; trích dẫn bổ sung; docstring và config chết; phiên bản thư viện; thuật ngữ "tổ hợp".
15. Dùng mục 5 của file này thay cho bộ Q&A cũ ở R3 §7, vì số liệu ở đó đã lỗi thời.
