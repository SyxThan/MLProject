# R3 — Phản biện báo cáo và kế hoạch slide

*Người phản biện đóng vai giám khảo môn Học máy (PTIT, TS. Nguyễn Xuân Đức). Tài liệu đã đọc: `docs/report/BaoCao_BTL.md`, `docs/report/Slide_Outline.md`, `docs/KetQua_Kaggle.md`, `docs/M0…M4`, `docs/M3b`, `README.md`, `reports/tables/*.csv`, một số hình trong `reports/figures/`, và slide môn học (`course_materials/text/`). Bản phản biện chỉ đọc, không sửa file nào của dự án.*

---

## 0. Tóm tắt nhận định

| Hạng mục | Đánh giá ngắn |
|---|---|
| Phương pháp ML | **Mạnh.** Có điền khuyết chỉ dùng quá khứ, unit test kiểm tra rò rỉ, backtest với điểm gốc trượt, so sánh với mô hình cơ sở, bootstrap và Diebold–Mariano, có cả SHAP và DL. Mức này vượt mặt bằng BTL thông thường. |
| Tính nhất quán số liệu | **Tốt.** Gần như mọi số trong báo cáo khớp với `KetQua_Kaggle.md` và CSV. Có khoảng 10 chỗ lệch, chủ yếu là số cũ, chữ in đậm đặt sai, hoặc kết luận chưa có bảng nào làm căn cứ (mục 2). |
| Báo cáo viết | **Điểm yếu lớn nhất.** Không có mục Tài liệu tham khảo. Hình không được chèn vào báo cáo, chỉ ghi tên file. Không có công thức hay giải thích trực giác cho mô hình ML (Ridge, RF, XGBoost, LSTM, TCN, WAPE, pinball). Không nêu (T, E, P). Văn chủ yếu là gạch đầu dòng. Còn placeholder và ghi chú nội bộ. Có mâu thuẫn ("Ngoài phạm vi: deep learning"). |
| Cân đối ML và OR | Phần tối ưu/mô phỏng chiếm khoảng 45% Chương 4–5 và khoảng 40% số slide. Với môn Học máy, phần này nên giảm xuống còn khoảng 25%. |
| Slide | 18 slide (1–17 và 8b) cho 15–20 phút là hơi nhiều. Thiếu slide về thiết kế đánh giá, siêu tham số, quá khớp và chẩn đoán phần dư, là những chủ đề giảng viên nhấn mạnh trong bài *Đánh giá mô hình*. |

### Ước lượng điểm (thang 10, cho phần BTL nhóm)

- **Hiện trạng: 7.5–8.5.** Nội dung kỹ thuật đủ cho mức 9 trở lên. Điểm bị kéo xuống vì hình thức báo cáo: thiếu tài liệu tham khảo, thiếu công thức, thiếu hình nhúng, còn placeholder. Thêm vào đó, phần ML chưa được trình bày theo đúng khung giảng viên dạy (T-E-P; tách vai trò tập huấn luyện/xác thực/kiểm tra; siêu tham số; quá khớp và đường cong học; bootstrap). Hội đồng có thể đánh giá là "nhóm làm nhiều tối ưu, ít học máy".
- **Sau khi sửa theo mục 1–6 dưới đây: 9.0–9.5.** Đề tài có những điểm mà giảng viên môn này thường đánh giá cao: chống rò rỉ, chia dữ liệu theo thời gian, khoảng tin cậy bootstrap, so sánh với mô hình cơ sở, diễn giải mô hình. Chỉ cần trình bày lại cho rõ, không phải làm thêm thí nghiệm lớn.
- Căn cứ đối chiếu với slide môn học: Slide1 (T-E-P, quy trình, "rò rỉ, lệch, trôi dữ liệu"), Slide2 (Ridge, phạt L2, biểu đồ phần dư, MAE/RMSE/R²), Slide6 (bagging, công thức phương sai `ρσ² + (1−ρ)σ²/B`, gradient boosting `F_m = F_{m−1} + η h_m`, XGBoost và dừng sớm), Model-assessment (vai trò 3 tập, "Kết quả trong tương lai: quá khứ để học, tương lai để xác thực", đường cong học có bias cao / phương sai cao, bootstrap phân vị 2.5–97.5%, bảng "Báo cáo thực nghiệm có thể kiểm chứng").

---

## 1. Cấu trúc và độ đầy đủ so với một báo cáo dự án ML chuẩn

| Thành phần | Hiện trạng | Đánh giá |
|---|---|---|
| Phát biểu bài toán (T, E, P) | Có bối cảnh và RQ1–RQ3, nhưng không phát biểu T-E-P | **Thiếu.** Đây là khung đầu tiên giảng viên dạy (Slide1, tr. 7) |
| Nghiên cứu liên quan | Bảng 5 dòng, 1 dòng "chưa xác định", kèm ghi chú nội bộ "Nhóm cần xác nhận lại…" | **Yếu**, chưa đủ để nộp |
| Dữ liệu | Tốt: nguồn, quy mô, missing, rủi ro rò rỉ của bản đã nội suy, lý do loại Tinkoff | Đạt |
| EDA | Có 4 phát hiện, nhưng không chèn hình | Thiếu hình và chú thích |
| Phương pháp | Liệt kê tên mô hình và cấu hình, không có công thức, không có trực giác, không có bảng không gian tìm kiếm siêu tham số | **Yếu nhất về mặt ML** |
| Thiết lập thực nghiệm | Rải rác ở 3.2, 4.1 và 4.4. Thiếu các chi tiết: số origin ngày (78), số mẫu huấn luyện, bảng tuning, phần cứng, thời gian huấn luyện | Cần gom thành một mục riêng |
| Kết quả | Đầy đủ số liệu, có kiểm định | Tốt, nhưng chỉ báo WAPE. Không có MAE/RMSE/Bias dù CSV đã có |
| Thảo luận | Có (Giáng sinh, DL so với cây, RQ3, cơ chế) | Tốt, nhưng trộn lẫn với phần Kết quả |
| Hạn chế | Tốt và trung thực | Đạt |
| Kết luận | Đạt | Đạt |
| **Tài liệu tham khảo** | **Không có** | **Thiếu nghiêm trọng** |
| Phụ lục | Có, nhưng số test và thứ tự notebook đã cũ (xem mục 2) | Sửa số |
| Hình và bảng | Hình chỉ được liệt kê tên file; bảng không đánh số, không có chú thích | **Thiếu nghiêm trọng về hình thức** |

### 1.1 Danh sách sửa cụ thể (mục → vấn đề → đề xuất)

**Trang bìa / đầu báo cáo**
- Vấn đề: còn placeholder `<tên thành viên>`, `<ngày nộp>`. Tên tài khoản Kaggle xuất hiện trong thân báo cáo (Chương 5).
- Sửa: điền tên, MSSV, nhóm, lớp, giảng viên, ngày nộp. Chuyển tên tài khoản Kaggle và đường link notebook xuống Phụ lục A.
- Tiêu đề phụ tiếng Anh giữ nguyên được. Tiêu đề chính có thể đổi "Machine Learning" thành "học máy".

**§1.2 — bổ sung T-E-P** (chèn ngay sau đoạn mục tiêu). Văn bản đề xuất:
> Theo định nghĩa của Mitchell, bài toán học của đề tài được phát biểu như sau.
> - **T (nhiệm vụ):** với mỗi ATM và mỗi ngày gốc t₀, dự báo lượng tiền rút trong 7 ngày tới, ŷ(t₀+h) với h = 1..7. Đây là bài toán **hồi quy có giám sát** trên chuỗi thời gian. Ngoài giá trị điểm, mô hình còn dự báo các phân vị P50/P80/P90.
> - **E (kinh nghiệm):** lịch sử rút tiền theo ngày của 111 ATM (NN5, 1996–1998) cùng lịch ngày lễ. Mỗi mẫu huấn luyện là một bộ (ATM, t₀, h) gồm 38 đặc trưng chỉ lấy từ dữ liệu đến hết ngày t₀.
> - **P (thước đo):** WAPE trên tập kiểm tra theo điểm gốc trượt là thước đo chính. Ngoài ra dùng MAE, RMSE và Bias. Với dự báo phân vị, dùng pinball loss và độ phủ. **Thước đo ở tầng quyết định:** tổng chi phí vận hành và mức phục vụ trong mô phỏng (RQ2, RQ3).

Đồng thời đổi "Đề tài muốn **chứng minh** chuỗi giá trị" thành "Đề tài nhằm **kiểm chứng thực nghiệm** chuỗi giá trị", vì kết quả là thực nghiệm, không phải chứng minh.

**§1.4 Phạm vi — mâu thuẫn**
- Vấn đề: dòng "Ngoài phạm vi: … **deep learning**" mâu thuẫn với §1.3, §4.1 và §5.1, nơi LSTM/TCN là một phần kết quả chính.
- Sửa: xóa "deep learning" khỏi danh sách "Ngoài phạm vi", hoặc thay bằng "mô hình Transformer / mô hình nền tảng chuỗi thời gian".

**§2.1 Nghiên cứu liên quan**
- Vấn đề 1: ghi chú nội bộ "> Bốn paper … Nhóm cần xác nhận lại …" và dòng "2024 *chưa xác định*" đang nằm trong bản nộp.
- Sửa: hoặc xác nhận paper 2024 (đọc toàn văn, ghi đủ tác giả, tạp chí, năm), hoặc **xóa dòng đó** và giữ 4 paper đã xác minh cùng Taieb et al. 2012 và Ekinci et al. 2019. Xóa ghi chú nội bộ.
- Vấn đề 2: câu "Các nghiên cứu về replenishment và cơ cấu mệnh giá … cho thấy XGBoost tốt nhất" không nêu tác giả.
- Sửa: ghi rõ tác giả, năm, nơi đăng, hoặc xóa câu.
- Vấn đề 3: các nhận định "Simutis: chi phí giảm khoảng 15–20%" và "Bandara: cạnh tranh được nhưng không vượt ETS" mới đối chiếu ở mức abstract (M0 đã ghi rõ). Nhận định về Bandara cần kiểm tra lại trong bảng kết quả NN5 của bài gốc trước khi viết là "không vượt ETS".
- Sửa: đọc toàn văn; nếu chưa đọc thì viết "theo tóm tắt của tác giả".

**§2.2 Cơ sở phương pháp — cần viết lại thành chương lý thuyết ML (khoảng 3–4 trang).** Đề xuất cấu trúc và công thức tối thiểu:
1. **Hồi quy tuyến tính và Ridge:** `min_θ Σ(yᵢ − θᵀxᵢ)² + λ‖θ‖²`. Nêu vai trò của phạt L2 (Slide2, tr. 23–24). Ghi rõ λ gần như không ảnh hưởng vì có khoảng 400 nghìn dòng (WAPE xác thực 15.30 ở λ = 1, 15.52 ở λ = 10⁵, theo `m2_ridge_alpha_tuning.csv`).
2. **Cây hồi quy và Random Forest:** cây chia nút theo SSE; bagging; công thức `Var(f̄) = ρσ² + (1−ρ)σ²/B` (Slide6, tr. 50) để giải thích vì sao `max_features = 0.33` làm giảm tương quan giữa các cây.
3. **Gradient boosting / XGBoost:** `F_m(x) = F_{m−1}(x) + η·h_m(x)`, hàm mục tiêu `Σ l(yᵢ, ŷᵢ) + Σ_k [γT_k + ½λ‖w_k‖²]`, dừng sớm theo tập xác thực (Slide6, tr. 55–63).
4. **Hồi quy phân vị:** pinball loss `L_τ(y, q) = max(τ(y − q), (τ − 1)(y − q))`; độ phủ = tỷ lệ `y ≤ q̂_τ`.
5. **Split-conformal:** `q̂_{τ,h} = Quantile_τ{(yᵢ − ŷᵢ)/sᵢ}` trên tập hiệu chỉnh ngoài mẫu, sau đó `P_τ = ŷ + s·q̂_{τ,h}`. Nêu giả định hoán đổi được (exchangeability), và giải thích vì sao Giáng sinh vi phạm giả định này.
6. **LSTM:** phương trình 3 cổng (một khối công thức). **TCN:** tích chập nhân quả giãn `(x ∗_d f)(t) = Σᵢ f(i)·x_{t − d·i}`; trường tiếp nhận `1 + 2(k−1)Σd = 125` với k = 3 và d = 1, 2, 4, 8, 16. Con số 125 khớp với M3b.
7. **Chiến lược Direct và Recursive:** `ŷ_{t₀+h} = f(x_{t₀}, lịch_{t₀+h}, h)`.
8. **Độ đo:** `WAPE = Σ|y − ŷ| / Σ|y| × 100%`, MAE, RMSE, sMAPE. Nêu lý do chọn WAPE: không chia cho từng y nhỏ hoặc bằng 0 như MAPE, và có trọng số theo khối lượng tiền nên gắn trực tiếp với chi phí.
9. **Kiểm định:** bootstrap ghép cặp theo origin (lấy mẫu lại 12 origin, B lần, CI theo phân vị 2.5–97.5%); thống kê DM `d̄ / √(LRV̂/T)` với LRV ước lượng bằng Newey–West, trễ 6. **Ghi rõ B**, vì bảng "báo cáo có thể kiểm chứng" ở slide Model-assessment tr. 57 yêu cầu nêu B.
10. **Phân cụm K-Means** (dùng cho đặc trưng cụm): nêu hàm mục tiêu và cách chọn k (xem câu hỏi Q14).
11. **SHAP:** một câu định nghĩa giá trị Shapley và phân rã cộng tính của dự đoán.

Phần tồn kho, MILP và rolling horizon chỉ nên giữ khoảng nửa trang. Chi tiết chuyển sang Phụ lục.

**§3 Dữ liệu và EDA**
- Chèn hình `01_network_total.png`, có tô màu 4 phần chia dữ liệu (nếu hình hiện tại đã có thì ghi chú thích), cùng `02_day_of_week.png` và `06_stl_decomposition.png`, kèm chú thích "Hình 3.x".
- Viết thêm 1–2 câu nối mỗi phát hiện EDA với đặc trưng tương ứng. Bảng "Phát hiện → Hệ quả" trong M1 làm việc này rất tốt; nên đưa bảng đó vào báo cáo.
- Bảng 3.2: thêm một cột tên tiếng Việt cho từng phần (tập huấn luyện / tập xác thực / tập kiểm tra (backtest) / giai đoạn mô phỏng). Nêu rõ "12 điểm gốc theo tuần, từ 1997-12-14 đến 1998-03-01, và 78 điểm gốc theo ngày".

**§4.1 Phương pháp dự báo**
- Thêm **bảng siêu tham số**, gồm không gian tìm kiếm và cấu hình được chọn, lấy từ `m3_xgb_tuning.csv` (5 cấu hình; chọn depth 8, min_child_weight 50, có atm_id, WAPE xác thực 14.90), `m3_rf_tuning.csv` (2 cấu hình; chọn max_features 0.33, min_samples_leaf 10, WAPE xác thực 14.78), `m2_ridge_alpha_tuning.csv` và `m3b_dl_tuning.csv`. Nói thẳng rằng lưới tìm kiếm nhỏ vì giới hạn thời gian, và tập xác thực không có Giáng sinh.
- Có sẵn một **ablation nhỏ** nên trình bày: XGBoost có và không có `atm_id` (WAPE xác thực 14.90 so với 15.03). Đây là bằng chứng rẻ cho thấy nhóm có phân tích đóng góp của đặc trưng.
- Đưa **sơ đồ tạo mẫu Direct** vào báo cáo: một dòng thời gian có t₀, các lag theo t₀, các lag cùng thứ của ngày mục tiêu, và 7 ngày mục tiêu.

**§4.2–4.4 (tối ưu và mô phỏng)**
- Rút gọn: mô hình MILP đầy đủ chuyển sang Phụ lục D. Trong thân báo cáo chỉ giữ ý tưởng (một đoạn văn), sơ đồ luồng "dự báo → kịch bản → phân vị tích lũy → MILP → mô phỏng" và bảng 5 chính sách.
- Sửa thuật ngữ: "dual của ràng buộc cân bằng" không xác định cho MILP. Cần ghi rõ là dual của LP sau khi cố định biến nguyên, hoặc bỏ cụm này.

**§5.1 Kết quả dự báo**
- Thêm MAE, RMSE và Bias% vào bảng (CSV `m3_backtest_overall.csv` đã có), vì MAE/RMSE là độ đo mà slide môn học dùng.
- Sửa chữ in đậm (xem mục 2, M4).
- Thêm hình **ΔWAPE so với XGBoost, có CI 95%** (mục 4).
- Ghi rõ SARIMA/ETS chỉ được đánh giá trên mạng lưới 20 ATM.
- Nhận xét rằng XGBoost quantile P50 có WAPE thấp nhất (17.41), sau đó giải thích vì sao P4 vẫn dùng XGBoost điểm cộng conformal: quantile XGB có độ phủ thấp có hệ thống.
- **Bổ sung mục "Chẩn đoán quá khớp"**: WAPE huấn luyện so với WAPE xác thực của Ridge, RF và XGB; đường cong học của DL (`m3b_learning_curves.png` đã có: LSTM có L1 xác thực đứng ở khoảng 0.160 trong khi L1 huấn luyện tiếp tục giảm xuống khoảng 0.148, tức là bắt đầu quá khớp, và dừng sớm ở epoch 30–34). Hiện báo cáo **không có từ "quá khớp" lần nào**.

**§5.2 RQ1**
- Câu "chiến lược Direct không bị thiệt so với Recursive" **chưa có thí nghiệm nào làm căn cứ**: M3 ghi rõ "Mình chưa chạy Recursive".
- Sửa thành: "Vì lag gần chỉ chiếm 0.4% tỷ trọng |SHAP| và WAPE gần như không đổi theo h, **có thể kỳ vọng** chiến lược Recursive không mang lại lợi ích. Đề tài chưa kiểm chứng trực tiếp điều này."
- Thêm `m3_shap_beeswarm.png` hoặc top-10 đặc trưng: `sdw_mean_8`, `days_since_christmas`, `sdw_mean_4`, `sdw_1`, `day_of_month`.

**§5.3–5.4 (RQ2, RQ3)**
- Giữ hai bảng chính. Chuyển phần độ nhạy và đánh đổi theo q sang "5.5 Phân tích bổ sung", hoặc sang Phụ lục.
- RQ3: nêu n = 9 nguồn dự báo. Spearman tính trên 9 điểm không độc lập (cùng kịch bản, cùng seed), nên không nên diễn giải như một kiểm định mạnh.

**§6 Kết luận**
- Mục 3: "rẻ hơn ROP truyền thống 2.4–12.2%" là so với P2. Nên tách thành hai con số: so với P2 (ROP với mean cùng thứ) là 2.4–12.2%, so với P3 (ROP với XGBoost) là 2.8–10.5%. Khoảng thứ hai **cô lập được đóng góp của tối ưu**, vì cùng dùng một dự báo.
- Thêm một đoạn "Bài học về học máy": (i) chống rò rỉ khi xử lý chuỗi thời gian; (ii) mô hình cây phi tuyến xử lý sự kiện hiếm tốt hơn tuyến tính và DL khi dữ liệu ít; (iii) độ chính xác điểm không đủ, hiệu chỉnh phân vị và dạng phân phối sai số mới quyết định chất lượng quyết định.

**Tài liệu tham khảo (thêm mới).** Dùng một định dạng thống nhất, ví dụ IEEE hoặc APA. Danh sách cần có:
- Đã dùng trong bài: Simutis et al. 2007; Žylius 2015 (DOI 10.12775/CJFA.2015.025); Vangala & Ravi 2020 (arXiv:2008.10365); Bandara, Bergmeir & Smyl (arXiv:1710.03222, sau đăng ở *Expert Systems with Applications*, 2020); Ekinci et al. 2019 (*Operational Research*, Springer); Taieb et al. 2012 (so sánh chiến lược multi-step trên NN5, *Expert Systems with Applications*).
- Nên bổ sung cho phần phương pháp (nhóm **tự kiểm tra lại** tên bài, năm và nơi đăng trước khi đưa vào): Crone et al. 2011 (cuộc thi NN5/NN3, *IJF*); Godahewa et al. 2021 (Monash Forecasting Archive); Breiman 2001 (Random Forests); Chen & Guestrin 2016 (XGBoost); Hochreiter & Schmidhuber 1997 (LSTM); Bai, Kolter & Koltun 2018 (TCN); Lundberg & Lee 2017 (SHAP); Koenker & Bassett 1978 (hồi quy phân vị); Lei et al. 2018 hoặc Vovk et al. 2005 (conformal); Diebold & Mariano 1995; Cleveland et al. 1990 (STL); Hyndman & Athanasopoulos, *Forecasting: Principles and Practice*; Huangfu & Hall 2018 (HiGHS); giáo trình của môn (Bishop 2006; James et al., *ISLR*).
- **Trích dẫn chưa xác minh cần gắn cờ hoặc bỏ:** paper 2024; câu "XGBoost tốt nhất trong nghiên cứu replenishment / mệnh giá" (chỉ có link ResearchGate); con số 15–20% của Simutis và nhận định "không vượt ETS" của Bandara (mới đọc abstract); Zenodo record 3889634 (M0 ghi là chưa xác minh; nên dẫn record 4656110/4656117 của Monash).

**Phụ lục**
- Sửa số lượng test và thứ tự notebook (mục 2).
- Thêm Phụ lục D (mô hình MILP đầy đủ), Phụ lục E (bảng tuning) và Phụ lục F (bảng độ nhạy, bảng đánh đổi theo q).

**Hình thức chung**
- Đánh số và chú thích tất cả bảng và hình ("Bảng 5.1 – …", "Hình 5.2 – …"), và nhắc đến từng hình trong văn bản.
- Chèn hình bằng `![Hình 5.1 …](../../reports/figures/xxx.png)`.
- Viết lại các mục gạch đầu dòng dài thành đoạn văn học thuật. Báo cáo hiện khoảng 4 800 từ; một BTL nhóm thường dài 8 000–12 000 từ, tức khoảng 25–35 trang.

---

## 2. Kiểm tra nhất quán số liệu

Nguồn chuẩn để đối chiếu: `docs/KetQua_Kaggle.md` và `reports/tables/*.csv`. **Gần 100 con số đã được đối chiếu.** Các con số sau đây **khớp** (có làm tròn): toàn bộ bảng 5.1 (trừ chữ in đậm), ΔWAPE và p của mọi phép kiểm định, coverage, SHAP, 6 bảng RQ2, tiết kiệm theo cặp, tiền nhàn rỗi, lượt, ATM-ngày thiếu tiền, 21/25 ô độ nhạy, service 32.4%, đánh đổi q, bảng RQ3, Spearman/Pearson, −20% và −11%, 700–1 300 mVND, các số EDA, phần chia dữ liệu, 2 096 ô được điền, độ mạnh STL 0.89 (0.887). **Báo cáo không còn số nào lấy từ lần chạy local** (đã tìm 1 007.4; 12.5%; 0.94; 31.5%; 2 450; 17.59; 53.6, không thấy).

### Danh sách lệch hoặc chưa truy được về bảng

| # | Vị trí | Báo cáo / slide ghi | Nguồn chuẩn | Đề xuất |
|---|---|---|---|---|
| M1 | Phụ lục A | "Có **27** unit test" | README: "**32** test"; `tests/` hiện có thêm `test_deep.py` và `test_prepare.py`. Con số 27 là số của M4, trước khi thêm DL | Đổi thành 32, hoặc chạy `pytest -q` để lấy số chính xác |
| M2 | Phụ lục A | Thứ tự chạy "`01 → 02 → 03 → (04a ‖ 04b)`" | README: "`01 → 02 → 03 → (03b ‖ 04a) → 04b`"; 04b cần output của 03b | Sửa theo README |
| M3 | Slide_Outline, dòng tiêu đề | "khoảng **15** slide" | Bảng liệt kê **18** slide (1–17 và 8b) | Sửa theo dàn ý mới ở mục 5 |
| M4 | §5.1, Bảng WAPE, chữ in đậm | Cột "Bỏ Giáng sinh" in đậm RF **14.81**; cột "Mạng lưới 20" in đậm RF **16.82**; cột "111 ATM" in đậm cả 17.41 lẫn 17.46 | `m3_backtest_overall.csv`: xgb_quantile ở all_111_ex_xmas = **14.65** và network_20 = **16.43**, đều thấp hơn RF | Mỗi cột chỉ in đậm giá trị nhỏ nhất (17.41 / 14.65 / 16.43), hoặc ghi chú "in đậm = tốt nhất trong các mô hình dự báo điểm" rồi in đậm TCN 17.46 / RF 14.81 / RF 16.82 |
| M5 | §5.3, độ nhạy | "p/h ≥ 1000 … từ khoảng −22% đến **+8%**" | Ô (p/h = 1000, f = 0.5) = **8.6** | Ghi "−21.6% đến +8.6%" hoặc "−22% đến +9%" |
| M6 | §5.1 | "pinball loss thấp hơn" (conformal so với quantile) | Đúng trên all_111 (6.727 < 6.768; 4.636 < 4.754). **Sai** ở P80 trên all_111_ex_xmas (5.786 > 5.689) và network_20 (6.417 > 6.333) | Thêm "trên toàn bộ 111 ATM; khi bỏ Giáng sinh, pinball P80 của quantile XGB thấp hơn một chút" |
| M7 | §5.1 | "Ngoài mùa Giáng sinh TCN 14.8–15.3%, XGB 14.9–15.1%" và "h = 7 Giáng sinh: LSTM 58%, TCN 54%, XGB 32%" | **Không có trong `reports/tables`**: `m3b_backtest_by_horizon.csv` chỉ có 56 dòng, không tách Giáng sinh. Số chỉ có trong `docs/M3b` | Xuất thêm bảng `m3b_backtest_by_horizon_xmas.csv` để mọi số đều truy được về bảng như cam kết ở đầu báo cáo |
| M8 | §5.2 | "chiến lược Direct không bị thiệt so với Recursive" | Không có bảng nào; M3 ghi "chưa chạy Recursive" | Hạ thành giả thuyết (xem §1.1) |
| M9 | §5.3 | P4 rẻ hơn P* ở S4 "ổn định qua **3** lần chạy" | M4 (local) ghi "qua **2** lần chạy". Lần chạy Kaggle có thể là lần thứ 3, nhưng các lần chạy trước không còn trong bảng | Ghi "lặp lại được ở cả lần chạy local và Kaggle" |
| M10 | §5.1 (không lệch, nhưng thiếu) | "XGBoost và RF không khác biệt (p = 0.65)" | DM p = 0.651 ✓; bootstrap ΔWAPE = −0.13 [−0.78; +0.36], p = 0.716 | Thêm ΔWAPE và CI để thống nhất với các dòng khác |
| M11 | Slide 12 (gây hiểu nhầm) | "rẻ hơn **ROP** 12.2%" | 12.2% là so với **P2** (ROP với mean cùng thứ). So với **P3** (ROP với XGBoost) chỉ **8.9%** | Ghi "rẻ hơn ROP truyền thống 12.2%, rẻ hơn ROP dùng cùng dự báo XGBoost 8.9%" |
| M12 | §3.1 so với M1 (ghi chú) | CV 0.28–0.60 | `m1_dataset_facts.csv` cho 0.28–0.60 ✓; M1 ghi 0.25–0.60 vì tính trên cửa sổ khác | Báo cáo đúng. Nếu muốn giữ số của M1 thì ghi rõ cửa sổ tính |

*Ghi chú:* M0 ghi "backtest 11 origin", trong khi báo cáo và M2 ghi 12 origin (1997-12-14 → 1998-03-01, đúng là 12). Báo cáo đúng, không cần sửa.

---

## 3. Mạch truyện và cân đối nội dung ML với OR

**Mạch "dự báo tốt hơn → phân bổ tốt hơn → rẻ hơn, phục vụ tốt hơn"** đã rõ ở §1.2 và ở RQ3. Đây là điểm sáng của đề tài. Hai vấn đề cần sửa:
1. Nhánh "phục vụ tốt hơn" **không đúng** ở S1: P4 có service 99.80% so với 99.87% của P2, và 15.2 ATM-ngày thiếu tiền so với 6.6. Câu chuyện nên là "**rẻ hơn với mức phục vụ tương đương**". Thông điệp đó trung thực, và vẫn mạnh.
2. Mắt xích "dự báo → quyết định" (RQ3) nằm cuối báo cáo, sau rất nhiều chi tiết OR. Người nghe dễ mất mạch. Nên đưa RQ3 lên ngay sau RQ2, gộp thành "**Dự báo → quyết định**", và trình bày hình `m4_tradeoff_rq3.png` (panel phải) như "biểu đồ chốt".

**Tỷ trọng hiện tại** (đếm theo dòng của Chương 4–5): phần dự báo khoảng 55%, phần tối ưu/mô phỏng khoảng 45%. Trên slide: 7 slide ML (4–9 và 8b), 6 slide OR (10–15).

**Đề xuất cân đối lại** (khoảng 70% ML, 25% tối ưu, 5% demo):
- **Giữ ở thân báo cáo phần OR:** ý tưởng "dùng phân vị của nhu cầu tích lũy thay vì cộng P90 từng ngày" (đây là điểm nối ML với quyết định, vì cần dự báo phân vị); bảng 5 chính sách; bảng chi phí và service; RQ3.
- **Chuyển sang phụ lục:** công thức MILP đầy đủ, big-M, chi tiết solver HiGHS/CBC, bảng chất lượng giải, heatmap độ nhạy (trong thân bài chỉ giữ một câu cảnh báo p/h = 50 → service 32.4%), bảng đánh đổi theo q, Module 2 (phân bổ một kỳ).
- **Bổ sung ML** (chủ yếu viết lại, gần như không cần chạy lại): chương lý thuyết (§1.1); bảng siêu tham số; chẩn đoán quá khớp và đường cong học; phân tích phần dư; ablation atm_id; phân tích lỗi theo ATM và theo cụm (`m3_backtest_by_atm_network.csv`: ATM khó nhất là T36 và T37, nhóm CV cao); thảo luận về hiệu chỉnh phân vị (phân vị là một dạng "hiệu chỉnh xác suất" theo đúng slide Model-assessment tr. 39).
- Liên hệ thêm với các chương của môn học: K-Means (học không giám sát), hồi quy phân vị và conformal (mô hình xác suất, Slide5), Ridge (Slide2), RF và XGBoost (Slide6). Nếu còn thời gian, có thể thêm **KNN hồi quy** (Slide4) làm mô hình cơ sở phi tham số, chạy rất nhanh trên đặc trưng đã chuẩn hóa. Bước này không bắt buộc.

---

## 4. Hình và bảng

### 4.1 Hình nên có cho báo cáo ML nhưng đang thiếu

| # | Hình đề xuất | Dữ liệu | Công sức |
|---|---|---|---|
| F1 | **Forest plot ΔWAPE so với XGBoost, CI 95% bootstrap** (Naive, mean cùng thứ, Ridge, RF, LSTM, TCN, ensemble), vạch dọc ở 0 | `m3_bootstrap_wape.csv`, `m3b_bootstrap_wape.csv` (đổi dấu/chiều cho thống nhất) | Thấp, chỉ cần vẽ |
| F2 | **Cột WAPE theo mô hình**, 2 màu (toàn bộ / bỏ Giáng sinh), nhóm theo họ mô hình (cơ sở, thống kê, ML, DL) | `m3b_wape_summary.csv` | Thấp |
| F3 | **Đường cong học của XGBoost**: WAPE huấn luyện và xác thực theo số cây (đánh dấu điểm dừng sớm), hoặc theo cỡ tập huấn luyện (đúng dạng hình ở Model-assessment tr. 42–43) | `evals_result()` khi fit lại; chạy nhanh trên CPU | Trung bình |
| F4 | **Bảng WAPE huấn luyện và xác thực** của Ridge / RF / XGB / LSTM / TCN, để nói về bias–phương sai | Tính lại từ model đã lưu | Thấp–trung bình |
| F5 | **Chẩn đoán phần dư** của XGBoost: histogram phần dư chuẩn hóa; phần dư theo thứ trong tuần (boxplot); phần dư theo ngày, có tô mùa Giáng sinh; ACF của phần dư | `artifacts/forecasts.parquet` | Thấp |
| F6 | **Thực tế và dự báo theo ngày** của XGB và TCN kèm dải P10–P90 cho 2 ATM, một ATM dễ và một ATM khó (T37), qua mùa Giáng sinh. Hình `m2_actual_vs_forecast.png` hiện chỉ có Ridge/Naive, mỗi tuần một điểm, nên không đủ | `forecasts_backtest_daily.parquet` | Thấp |
| F7 | **Sơ đồ phần chia dữ liệu theo thời gian** và **sơ đồ tạo mẫu Direct** (t₀, lag, ngày mục tiêu) | Vẽ tay hoặc dùng draw.io | Thấp |
| F8 | **Sơ đồ toàn hệ thống**: dữ liệu → đặc trưng → mô hình → phân vị/kịch bản → MILP → mô phỏng → KPI | Vẽ tay | Thấp |
| F9 | Độ phủ P80/P90 theo h của **conformal và quantile** trên cùng một hình | `m3_quantile_by_horizon.csv` | Thấp |

*Ma trận nhầm lẫn:* đề tài là bài toán hồi quy nên không bắt buộc có. Nếu muốn nối với Slide3 và bài Model-assessment, có thể coi "cảnh báo ATM sắp hết tiền" là bài toán phân lớp nhị phân và báo precision/recall. Đây là phần tùy chọn.

*Nhãn hình:* các hình hiện có nhãn tiếng Anh (ví dụ "Total operating cost", "WAPE by horizon"). Nên Việt hóa hoặc ít nhất thống nhất một ngôn ngữ. Trong `m4_tradeoff_rq3.png` (panel phải), nhãn `xgboost`/`ens_xgb_lstm`/`random_forest` và `lstm`/`dow_mean_8w` chồng lên nhau. Nên bỏ oracle ra một ô riêng, hoặc phóng to vùng WAPE 16–25 rồi ghi chú oracle bằng chữ.

### 4.2 Hình hiện có, đặt ở slide nào (theo dàn ý mới ở mục 5)

| Hình | Slide |
|---|---|
| `01_network_total.png` | S4 (dữ liệu và phần chia) |
| `02_day_of_week.png`, `06_stl_decomposition.png` | S5 (EDA → đặc trưng) |
| `03_day_of_month.png`, `04_atm_variability.png`, `05_correlation_heatmap.png`, `A1_missing_zero_pattern.png` | Slide dự phòng / phụ lục |
| `m3_accuracy_coverage.png` (panel giữa) hoặc `m3b_dl_vs_ml.png` (panel phải) | S10 (Giáng sinh) |
| `m3b_dl_vs_ml.png` (panel trái) | S11 (DL so với ML theo h) |
| `m3b_learning_curves.png` | S10 (quá khớp, dừng sớm) |
| `m3_shap_bar.png` (+ `m3_shap_beeswarm.png` ở slide dự phòng) | S12 |
| `m3_quantile_band.png` + F9 | S13 |
| `m4_policy_comparison.png` | S15 |
| `m4_tradeoff_rq3.png` (phải) | S15 (RQ3) |
| `m4_tradeoff_rq3.png` (trái), `m4_daily_cash_S1.png`, `m4_sensitivity_heatmaps.png` | Slide dự phòng |
| `m2_wape_horizon_origin.png`, `m2_actual_vs_forecast.png` | Không cần dùng (F6 thay thế) |

---

## 5. Slide: đánh giá dàn ý 18 slide và đề xuất dàn ý mới

### 5.1 Nhận xét dàn ý hiện tại
- **Ưu điểm:** tiêu đề dạng kết luận (rất tốt); có số liệu cụ thể; có ghi chú "mô phỏng" và cách gọi P*; có demo.
- **Thời lượng:** 18 slide trong 15–20 phút là khoảng 1 phút mỗi slide, và còn phải trừ 2–3 phút cho demo. Các slide 10, 11, 13 và 14 (OR) sẽ bị nói vội.
- **Thiếu:** T-E-P; **thiết kế đánh giá** (vai trò 3 tập, rolling-origin, vì sao không dùng K-fold); **siêu tham số, quá khớp và đường cong học**; giới thiệu mô hình ở mức trực giác (Ridge, RF, XGB, LSTM, TCN); hình CI.
- **Thừa hoặc nên gộp:** slide 10 và 11 (phương pháp tối ưu và mô phỏng) gộp thành một; slide 12, 13 và 15 (RQ2, đánh đổi, RQ3) gộp thành hai; slide 14 (độ nhạy) chuyển sang slide dự phòng, chỉ giữ một câu cảnh báo; slide 3 (nghiên cứu liên quan) rút gọn còn 3 dòng.
- **Demo:** quay sẵn video 60–90 giây để dự phòng khi Streamlit lỗi. Không chạy MILP trực tiếp nếu máy chậm.

### 5.2 Dàn ý đề xuất (16 slide chính, khoảng 17 phút, cộng demo 2 phút và slide dự phòng)

| # | Tiêu đề (dạng kết luận) | Nội dung / hình | Thời gian |
|---|---|---|---|
| 1 | Dự báo tốt hơn giúp tiếp quỹ ATM rẻ hơn 9–12% với mức phục vụ tương đương | Tên đề tài, nhóm; một câu kết quả; sơ đồ 4 bước | 0:30 |
| 2 | Bài toán học: hồi quy 7 ngày tới cho 111 ATM, đo bằng WAPE và chi phí vận hành | **T-E-P**, hai rủi ro ngược chiều, RQ1–RQ3 | 1:00 |
| 3 | Nghiên cứu trước dự báo hoặc tối ưu; ít nghiên cứu đo WAPE → chi phí | 3–4 paper đã xác minh, khoảng trống | 0:45 |
| 4 | NN5: 111 ATM, 791 ngày; tự điền khuyết chỉ bằng quá khứ để tránh rò rỉ | Bảng thông số; sơ đồ phần chia (F7); rủi ro của bản "không missing" | 1:00 |
| 5 | Nhu cầu do lịch quyết định: thứ Năm 1.5×, Giáng sinh là cú sốc lớn nhất | `02_day_of_week`, `06_stl`; EDA → đặc trưng | 1:00 |
| 6 | Dự báo Direct: một mô hình global, 38 đặc trưng, tất cả lấy từ dữ liệu ≤ t₀ | Sơ đồ tạo mẫu (F7); chuẩn hóa theo mean 28 ngày; 2 unit test rò rỉ | 1:00 |
| 7 | Từ tuyến tính đến cây và mạng neural: 5 mô hình, cùng tập thông tin | Ridge (L2), RF (bagging), XGBoost (boosting `F_m = F_{m−1} + ηh_m`), LSTM, TCN (tích chập nhân quả giãn); một công thức hoặc hình trực giác cho mỗi mô hình | 1:30 |
| 8 | Đánh giá như khi triển khai thật: quá khứ để học, tương lai để kiểm tra | Tập huấn luyện → xác thực (tinh chỉnh, dừng sớm) → kiểm tra (12 điểm gốc tuần và 78 điểm gốc ngày); WAPE; bootstrap theo origin và DM; vì sao không dùng K-fold | 1:00 |
| 9 | Mô hình cây giảm WAPE từ 30.7% xuống 17.7%; XGB, RF và TCN ngang nhau | F2 + **F1 (forest plot CI)**; DM p | 1:30 |
| 10 | Giáng sinh chiếm phần lớn sai số; dừng sớm giữ được mô hình khỏi quá khớp | Panel "WAPE theo origin" (35.5% / 74.5% / 104.8%); `m3b_learning_curves`; bảng huấn luyện và xác thực (F4) | 1:15 |
| 11 | DL: TCN ngang XGBoost, LSTM kém hơn vì chỉ có một mùa Giáng sinh để học | `m3b_dl_vs_ml` (trái); h = 7: 58% / 54% / 32% | 1:00 |
| 12 | Chu kỳ tuần và mùa lễ chiếm 3/4 tỷ trọng giải thích, lag gần chỉ 0.4% | `m3_shap_bar`; ablation atm_id | 0:45 |
| 13 | Dự báo phân vị: conformal phủ gần mức danh nghĩa (0.78/0.88), quantile XGB hẹp (0.72/0.82) | `m3_quantile_band` + F9; pinball | 1:00 |
| 14 | Từ dự báo đến quyết định: kịch bản sai số → phân vị nhu cầu tích lũy → MILP cuốn chiếu | Sơ đồ F8; bảng P1–P4, P*; 6 kịch bản; mô phỏng 70 ngày × 5 seed (gộp slide 10 và 11 cũ) | 1:15 |
| 15 | P4 rẻ nhất ở 6/6 kịch bản; WAPE càng thấp thì chi phí càng thấp (Spearman 0.95) | `m4_policy_comparison` (trái) + `m4_tradeoff_rq3` (phải); S1: −12.2% so với P2, −8.9% so với P3; cái giá là service 99.80 so với 99.87; cảnh báo p/h | 1:45 |
| 16 | Kết luận, hạn chế và hướng phát triển | 3 kết luận ML, 1 kết luận vận hành; dữ liệu UK, chi phí mô phỏng; chance constraint, dữ liệu VN | 1:00 |
| 17 | Demo dashboard | Video hoặc chạy trực tiếp | 2:00 |
| — | **Slide dự phòng (không trình chiếu)** | Công thức MILP; HiGHS và CBC; độ nhạy; đánh đổi theo q; P* ở S4; bảng tuning; SHAP beeswarm; tương quan giữa ATM; cụm K-Means; MAE/RMSE đầy đủ | — |

**Tổng:** khoảng 17 phút cộng 2 phút demo. Nếu bị giới hạn 15 phút: gộp slide 3 vào slide 2, gộp slide 12 vào slide 9, và cắt demo còn 1 phút.

**Phân vai gợi ý:** người 1 (slide 1–5), người 2 (slide 6–9), người 3 (slide 10–13), người 4 (slide 14–17). Mỗi người cần nắm Q&A của phần mình.

---

## 6. Ngôn ngữ và thuật ngữ

### 6.1 Thuật ngữ cần thống nhất
Báo cáo hiện dùng "validation" 3 lần, "train" 9 lần, "test" 14 lần, "feature" 10 lần, nhưng **"đặc trưng" 0 lần, "siêu tham số" 0 lần, "quá khớp" 0 lần**. Ngoài ra, "kiểm định" đang được dùng cho kiểm định thống kê, trong khi slide RF của môn lại gọi validation là "tập kiểm định". Để tránh nhầm, đề xuất:

| Tiếng Anh | Dùng trong báo cáo | Ghi chú |
|---|---|---|
| train / validation / test | **tập huấn luyện / tập xác thực / tập kiểm tra** | Theo slide Model-assessment. Dành "kiểm định" cho *kiểm định thống kê* (bootstrap, DM) |
| feature | đặc trưng | |
| hyperparameter, tuning | siêu tham số, tinh chỉnh siêu tham số | |
| overfitting / underfitting | quá khớp / chưa khớp | |
| early stopping | dừng sớm | |
| baseline | mô hình cơ sở | |
| leakage | rò rỉ dữ liệu | |
| backtest (rolling-origin) | kiểm tra ngược với điểm gốc trượt | Lần đầu ghi kèm tiếng Anh |
| origin, horizon | ngày gốc t₀, tầm dự báo h | |
| lag, rolling mean | độ trễ (lag), trung bình cửa sổ trượt | |
| embedding | vector nhúng | |
| dilation, receptive field | độ giãn, trường tiếp nhận | |
| ensemble | tổ hợp mô hình | |
| pinball loss, coverage | hàm mất mát pinball (mất mát phân vị), độ phủ | |
| conformal prediction | dự báo conformal | Giải thích một câu ở lần đầu |
| service level | mức phục vụ | Báo cáo đang dùng tiếng Anh 4 lần |
| lead time | thời gian giao (lead time) | |
| policy | chính sách | Hiện dùng lẫn "policy" (5 lần) và "chính sách" |
| rolling horizon | kế hoạch cuốn chiếu (rolling horizon) | |
| oracle | dự báo hoàn hảo | |
| seed | hạt giống ngẫu nhiên (seed) | |
| solver, gap | bộ giải, khoảng cách tối ưu (gap) | |
| trade-off | đánh đổi | |

**Quy tắc:** lần đầu xuất hiện ghi "thuật ngữ tiếng Việt (English)", từ lần sau chỉ dùng tiếng Việt. Thêm **bảng thuật ngữ và ký hiệu** ở đầu báo cáo (y, ŷ, t₀, h, s, K_i, I_i, x_i, u_i, p, h, f, B, L, q).

### 6.2 Văn phong
- Báo cáo đang ở dạng "ghi chú kỹ thuật": gạch đầu dòng lồng nhau, mũi tên "→", câu cụt. Báo cáo học thuật nên viết thành đoạn văn: mỗi mục mở bằng câu chủ đề, đưa bằng chứng (số và hình), rồi kết bằng ý nghĩa.
- Tránh từ khẳng định quá mạnh: "chứng minh" (§1.2) → "kiểm chứng"; "rẻ nhất" → "có chi phí trung bình thấp nhất trong các chính sách khả thi".
- Viết đầy đủ các dạng viết tắt khi xuất hiện lần đầu: mVND, GB (lễ Anh), WAPE, sMAPE, DM, CI, ROP, MILP, VRP, SHAP, STL, CV.
- Bỏ các ghi chú nội bộ (dòng "> Bốn paper…", "tài khoản …") khỏi thân bài.
- Thống nhất cách viết số: báo cáo đang dùng "1 601.6" (khoảng trắng hàng nghìn) và dấu chấm thập phân. Có thể giữ cách này nhưng phải dùng thống nhất, kể cả trong hình.

---

## 7. Danh sách câu hỏi dự kiến của hội đồng (Q&A)

| # | Câu hỏi | Trả lời gợi ý (dựa trên số liệu của dự án) |
|---|---|---|
| Q1 | Phát biểu bài toán theo (T, E, P)? Đây là học có giám sát hay không giám sát? | T: hồi quy lượng rút tiền h = 1..7 ngày cho từng ATM. E: lịch sử 111 ATM × 791 ngày cùng lịch lễ. P: WAPE (chính), MAE/RMSE, pinball/độ phủ, và tổng chi phí ở tầng quyết định. Đây là học có giám sát. K-Means (cụm hành vi) là phần học không giám sát phụ trợ. |
| Q2 | Vì sao không dùng K-fold cross-validation? | Dữ liệu có thứ tự thời gian. K-fold sẽ dùng tương lai để dự báo quá khứ, gây rò rỉ. Nhóm làm theo nguyên tắc "quá khứ để học, tương lai để xác thực" của slide Model-assessment: huấn luyện 581 ngày → xác thực 56 ngày (tinh chỉnh, dừng sớm) → kiểm tra 84 ngày với 12 điểm gốc trượt theo tuần (và 78 điểm gốc theo ngày) → 70 ngày mô phỏng chưa từng dùng. |
| Q3 | Làm sao chắc chắn không có rò rỉ dữ liệu? | (i) Không dùng bản NN5 "không missing", vì bản này điền bằng median của toàn chuỗi, kể cả tương lai. Nhóm tự điền 2 096 ô bằng median các ngày cùng thứ trong quá khứ. (ii) Mọi đặc trưng đều có ngày ≤ t₀. (iii) Unit test: đặt y[t] = t rồi kiểm tra chỉ số; thay toàn bộ dữ liệu sau t₀ rồi kiểm tra đặc trưng không đổi; có test tương tự cho cửa sổ đầu vào của DL. (iv) Chuẩn hóa dùng mean 28 ngày trong quá khứ. |
| Q4 | Vì sao dùng WAPE mà không dùng MAPE hay RMSE? | MAPE không xác định hoặc bùng lên khi y gần 0 (có 419 ô bằng 0). WAPE = Σ|e|/Σ|y| có trọng số theo khối lượng tiền, nên gắn trực tiếp với chi phí, và so được giữa các ATM có quy mô khác nhau. Nhóm vẫn báo cáo RMSE: XGB 5.14 so với Naive 9.20 trên 111 ATM. |
| Q5 | Siêu tham số được chọn thế nào? Có quá khớp không? | Chọn trên tập xác thực. XGB thử 5 cấu hình; chọn depth 8, min_child_weight 50, có atm_id (WAPE xác thực 14.90), dừng sớm ở khoảng 93 cây. RF thử 2 cấu hình (14.78). Ridge gần như không nhạy với λ (15.30 → 15.52). DL dừng sớm với patience 10; LSTM dừng ở epoch 30–34, khi L1 xác thực đứng ở khoảng 0.160 trong lúc L1 huấn luyện vẫn giảm, tức là bắt đầu quá khớp. Lưới tìm kiếm nhỏ vì giới hạn thời gian; đây là một hạn chế. |
| Q6 | XGB và RF có khác nhau không? Sao lại chọn XGBoost cho P4? | Không khác có ý nghĩa: DM p = 0.65, ΔWAPE bootstrap −0.13 [−0.78; +0.36]. Chọn XGB vì có sẵn hàm mục tiêu phân vị, huấn luyện nhanh (RF mất khoảng 4–6 phút mỗi cấu hình), có SHAP TreeExplainer. Ở tầng quyết định, chi phí cũng chồng lấn: XGB 1 013.8 ± 6.5, RF 1 025.2 ± 10.3. |
| Q7 | Với 12 điểm gốc, kiểm định có đáng tin không? | Đó là lý do CI rộng, ví dụ XGB so với Naive là [−23.9; −5.2]. Nhóm bổ sung bằng DM gộp trên 84 ngày (Newey–West, trễ 6) và lặp lại với 78 điểm gốc theo ngày; kết luận giữ nguyên (XGB so với Ridge: p = 0.016 theo tuần, 0.014 theo ngày). Chưa hiệu chỉnh đa so sánh. Nếu dùng Bonferroni cho khoảng 10 phép so sánh (ngưỡng 0.005): bootstrap cho p ≈ 0 với XGB/TCN so với Naive, mean cùng thứ và Ridge, nên các kết luận này vẫn đứng. Một số p của DM lại trở thành ở mức biên: XGB–Ridge 0.016, XGB–SARIMA 0.028, XGB–ETS 0.018, XGB–Naive 0.006. Nên chuẩn bị sẵn câu trả lời này và ghi rõ B. |
| Q8 | Vì sao Ridge kém mô hình cây tới 6 điểm WAPE? | Hiệu ứng Giáng sinh là phi tuyến và có ngưỡng (tăng mạnh trước lễ, sụt sau lễ). Mô hình tuyến tính không tách được theo `days_to/since_christmas`. Tuần 1997-12-21: Ridge 74.5%, XGB 35.5%. Khi bỏ Giáng sinh, khoảng cách thu hẹp còn 17.9 so với 15.1. |
| Q9 | Vì sao LSTM kém hơn TCN và XGBoost? DL có phải luôn tốt hơn không? | Tập huấn luyện chỉ có một mùa Giáng sinh (1996). Ở h = 7 trong mùa lễ, LSTM sai 58%, TCN 54%, XGB 32%. Ngoài mùa lễ, TCN ngang XGB (14.8–15.3% so với 14.9–15.1%). Với 111 chuỗi × khoảng 2 năm, DL không có lợi thế; kết quả này khớp với Vangala & Ravi (2020). TCN tốt hơn LSTM có ý nghĩa (p = 0.001). |
| Q10 | Vì sao chọn Direct mà không phải Recursive? | Recursive tích lũy sai số qua các bước. Lag gần chỉ chiếm 0.4% tỷ trọng |SHAP| và WAPE gần như phẳng theo h (17.6% → 18.2%), nên Recursive khó mang lại lợi ích. **Nói thẳng:** nhóm chưa chạy Recursive để so sánh trực tiếp. |
| Q11 | Conformal là gì? Vì sao độ phủ P90 chỉ đạt 0.876 chứ không phải 0.90? | Lấy phân vị của phần dư chuẩn hóa trên tập hiệu chỉnh ngoài mẫu (theo từng h) rồi cộng vào dự báo điểm. Bảo đảm độ phủ chỉ đúng khi dữ liệu hoán đổi được. Mùa Giáng sinh trong tập kiểm tra vi phạm giả định này; khi bỏ Giáng sinh, độ phủ là 0.889. Quantile XGB hẹp có hệ thống (0.817). |
| Q12 | XGB quantile có WAPE P50 thấp nhất (17.41), sao P4 không dùng? | Vì P4 cần **phân vị đúng mức** (P90) để giữ tiền dự phòng, không chỉ cần trung vị tốt. Quantile XGB chỉ phủ 0.82 thay vì 0.90, sẽ gây thiếu tiền. Phân vị của **nhu cầu tích lũy** được lấy từ 300 kịch bản sai số khối 7 ngày, không cộng P90 từng ngày. |
| Q13 | WAPE tốt hơn có chắc chắn cho chi phí thấp hơn không? | Gần như đơn điệu: Spearman 0.95 trên 9 nguồn (0.93 khi bỏ oracle). Từ Naive sang XGB, chi phí giảm khoảng 20%; từ XGB sang dự báo hoàn hảo, giảm thêm khoảng 11%. Nhưng TCN có WAPE chỉ kém XGB 0.15 điểm mà giữ thêm khoảng 690 mVND tiền nhàn rỗi, vì phần dư rộng hơn. Vì vậy **phân phối sai số** cũng quan trọng, không chỉ WAPE. |
| Q14 | K-Means chọn k = 4 thế nào? Cụm có giúp gì không? | k = 4 được chọn để diễn giải dễ, không tối ưu bằng elbow hay silhouette (đây là hạn chế; nên bổ sung silhouette ở phụ lục). Đóng góp của cụm nhỏ: nhóm "định danh ATM / cụm" chiếm 5.2% tỷ trọng |SHAP|, phần lớn đến từ `atm_id`. Cụm chủ yếu dùng để chọn mạng lưới đa dạng và để diễn giải. |
| Q15 | Tiết kiệm 12% có thật không, khi chi phí là do nhóm tự đặt? | Đây là con số mô phỏng, phụ thuộc p/h và f. Độ nhạy cho thấy P4 rẻ hơn P2 ở 21/25 tổ hợp: 15–49% khi p/h = 50, 6–16% khi p/h = 300, và dao động quanh 0 khi p/h ≥ 1000. Ở p/h = 50 và f = 8, service tụt còn 32.4%, nên cần thêm ràng buộc mức phục vụ tối thiểu. Kết luận định tính (tối ưu dựa trên dự báo tốt hơn ROP) đứng vững; con số % chỉ có ý nghĩa minh họa. |
| Q16 | Vì sao P4 thiếu tiền nhiều hơn P2 (15.2 so với 6.6 ATM-ngày)? | Đây là đánh đổi có chủ đích theo hàm chi phí: với p/h ≈ 305 và f = 2, để thiếu một ít tiền rẻ hơn đi thêm lượt hoặc giữ thêm vốn. Service vẫn 99.80% so với 99.87%, trong khi tiền nhàn rỗi giảm 28% và số lượt giảm từ 509 xuống 450. |
| Q17 | Sao P4 lại rẻ hơn P* (thông tin hoàn hảo) ở S4? | P* chỉ nhìn trước 7 ngày và bị giới hạn 3 giây mỗi lần giải (ở S4, 78% lần giải chạm giới hạn, gap 3.0%), nên P* không phải cận dưới toàn cục. Ngân sách bị siết làm quyết định ngắn hạn kém tối ưu. Chênh lệch là 2.1%. |
| Q18 | Dữ liệu UK 1996–98 có áp dụng được cho Việt Nam không? | Không áp dụng trực tiếp các con số. Phương pháp (đặc trưng lịch, chống rò rỉ, phân vị, MILP) chuyển sang được, nhưng cần lịch Tết âm lịch, ngày lương VN và dữ liệu thật. Đây là hướng phát triển đã nêu. |
| Q19 | Sao không dùng SVM hay KNN đã học trong môn? | SVR với kernel có chi phí khoảng O(n²) trên khoảng 400 nghìn dòng, không khả thi. Vangala & Ravi cũng cho thấy RF tốt hơn SVR. KNN hồi quy có thể làm mô hình cơ sở phi tham số; nhóm chưa làm (nếu kịp, nên thêm). |

---

## 8. Danh sách việc cần làm, xếp theo ưu tiên

1. **(Bắt buộc)** Thêm mục Tài liệu tham khảo; xóa placeholder và ghi chú nội bộ; sửa §1.4 ("deep learning"); sửa M1–M6 và M11.
2. **(Bắt buộc)** Viết lại §2.2 thành chương lý thuyết ML có công thức; thêm T-E-P vào §1.2.
3. **(Bắt buộc)** Chèn hình có số và chú thích; thêm F1 (CI) và F2.
4. **(Nên làm)** Thêm bảng siêu tham số; bảng WAPE huấn luyện và xác thực (F4); F5 (phần dư); xuất bảng Giáng sinh theo h (M7); hạ câu về Recursive thành giả thuyết (M8).
5. **(Nên làm)** Cân đối lại nội dung: chuyển MILP, độ nhạy và đánh đổi theo q sang phụ lục; đổi câu chuyện thành "rẻ hơn với mức phục vụ tương đương".
6. **(Nên làm)** Viết lại slide theo dàn ý 5.2; tập Q&A theo mục 7; quay video demo dự phòng.
7. **(Tùy chọn)** F3 (đường cong học của XGB), KNN làm mô hình cơ sở, silhouette cho K-Means, góc nhìn phân lớp "cảnh báo hết tiền".
