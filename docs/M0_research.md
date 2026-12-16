# M0 — Nghiên cứu, xác minh dữ liệu, config v1

*Ngày: 2026-11-22. Mọi con số về dữ liệu dưới đây được tính bằng code (`src/data/nn5_loader.py`) trên file trong thư mục BTL, không chép từ tài liệu.*

## 1. Thông số NN5 thực tế (đã kiểm tra)

| Thuộc tính | Giá trị |
|---|---|
| File dùng | `nn5_daily_dataset_with_missing_values.ts` (định dạng Monash TSF) |
| Số chuỗi | 111 (T1…T111), cùng độ dài |
| Khoảng ngày | 1996-03-18 (thứ Hai) → 1998-05-17, 791 ngày (735 ngày train gốc của cuộc thi + 56 ngày test) |
| Tần suất | ngày; horizon gốc của cuộc thi là 56 |
| Đơn vị | **không công bố**. Header chỉ ghi là "daily cash withdrawals from ATMs in UK". TB 18.45 / ATM-ngày, max 95.96 |
| Missing (`?`) | 1 677 ô = **1.91%**; cả 111 chuỗi đều có missing, nhiều nhất 29 ô/chuỗi; chỉ 4 ô trong 56 ngày cuối |
| Số 0 | 419 ô (0–12 ô/chuỗi). Khả năng cao là ATM ngừng hoạt động (nhu cầu bị kiểm duyệt), không phải nhu cầu bằng 0 |
| TB theo chuỗi (min/Q1/med/Q3/max) | 7.81 / 15.12 / 18.08 / 21.74 / 38.62 |
| CV theo chuỗi | 0.28 / 0.37 / 0.41 / 0.46 / 0.60 |
| Mùa vụ tuần | Cao nhất thứ Năm (TB 27.7), thấp nhất thứ Bảy (12.7) |
| Ngày missing đồng loạt (>20 chuỗi) | 1996-05-04, 05-25, 11-30; 1997-04-30, 06-13/14, 06-20/21, 11-14 |

**So sánh hai bản:** trên các ô quan sát được, hai bản giống hệt nhau (sai khác tuyệt đối lớn nhất = 0). Theo mô tả trên Zenodo, bản "without missing" điền mỗi ô trống bằng **median của tất cả các ngày cùng thứ trong toàn bộ chuỗi**, tức là có dùng dữ liệu tương lai. Đó là leakage, nên **pipeline dùng bản có missing** và tự điền: median của tối đa 4 giá trị cùng thứ **trong quá khứ**, nếu không có thì lấy median 28 ngày trước đó. Số 0 cũng được coi là missing (`zeros_as_missing: true`) và gắn cờ `is_imputed`. Sau khi điền: 2 096 ô được điền, không còn NaN. Unit test `tests/test_imputation.py` kiểm tra rằng thay đổi dữ liệu tương lai không làm đổi giá trị đã điền (2/2 test pass).

**Zenodo record:** Mình chưa xác minh được record 3889634 mà tài liệu ghi. Kết quả tìm kiếm trả về các record của Monash archive là [4656110](https://zenodo.org/record/4656110) và [4656117](https://zenodo.org/records/4656117) (bản có / không có missing). Bạn đã có sẵn file local nên việc này không chặn tiến độ. Trên Kaggle Datasets mình không tìm thấy bản NN5 chính thức, nên đề xuất upload file `.ts` lên thành **Private Dataset** (slug ví dụ `nn5-daily-atm`).

## 2. Bộ dữ liệu "Tinkoff ATM" (đã kiểm tra file `tinkoffatm.zip`)

Đây **không phải** bài toán độ phổ biến theo vị trí. Đây là dữ liệu giao dịch, nhưng **không đủ tốt để đưa vào pipeline**:
- `train_kaggle.csv` có đúng 1 048 575 dòng, bằng giới hạn số dòng của Excel. File bị cắt cụt: ATM 106 dừng ở 2018-04-29, các ATM khác chạy đến 2018-09-30.
- Train chỉ có 20 ATM (2017-06 → 2018-09), trong khi `test_kaggle.csv` có 106 ATM (2018-10-01→07). Hai tập không khớp nhau.
- `operation_type` (0,1,2,4,5,6) không có nhãn, `operation_value` đã ẩn danh và mang cả dấu âm lẫn dương, nên không phân biệt chắc chắn được rút hay nạp.
- `kaggle_partners_2015_2016.csv` (104 ATM, 2015-01-01→2015-10-16, 23 504 dòng, có `trxn_amt_rub`, `trxn_cnt`) là chuỗi theo ngày nhưng thưa và ngắn.

→ **Loại khỏi pipeline**, chỉ nhắc trong Related Work / Hạn chế. Nếu còn thời gian, có thể dùng file partners để kiểm tra độ bền ngoài mẫu (tùy chọn).

## 3. Related Work — 4 paper (2007, 2015, 2020, 2024)

> ⚠️ Mình **không có tài liệu gốc** liệt kê 4 paper này. Bên dưới là các ứng viên khớp năm và chủ đề mà mình tìm được. Mình mới đọc abstract hoặc trang index, **chưa đọc toàn văn**. Bạn cần xác nhận đúng paper trước khi trích dẫn.

| Năm | Paper (ứng viên) | Nội dung chính (theo abstract) | Liên hệ với BTL |
|---|---|---|---|
| 2007 | Simutis, Dilijonas, Bastina, Friman, *Optimization of Cash Management for ATM Network*, Information Technology and Control 36(1A) — [link](https://itc.ktu.lt/index.php/ITC/article/view/11829) | ANN dự báo nhu cầu ngày cho từng ATM, sau đó tối ưu lượng nạp theo chi phí vốn, chi phí nạp và chi phí dịch vụ. Mô phỏng cho thấy chi phí giảm khoảng 15–20% khi lãi suất cao và chi phí nạp thấp | Cùng khung "dự báo → tối ưu" với BTL. Kết quả của họ phụ thuộc tỷ lệ chi phí, đây là lý do BTL cần phân tích độ nhạy p/h, f |
| 2015 | Žylius, *Evaluation of ATM Cash Demand Process Factors Applied for Forecasting with CI Models*, Copernican J. Finance & Accounting 4(2):211–235, DOI 10.12775/CJFA.2015.025 — [link](https://apcz.umk.pl/CJFA/article/view/8205) | 8 ATM thật, 33 tháng. Phân tích các yếu tố: mùa vụ tuần/tháng/năm, ngày lễ (kể cả lễ không cố định như Easter), ngày lương, structural break, phương sai thay đổi | Cơ sở cho các feature day_of_month, holiday, days_to_holiday và việc dùng thêm rolling std |
| 2020 | Vangala & Ravi, *ATM Cash Demand Forecasting in an Indian Bank with Chaos and Deep Learning*, arXiv:2008.10365 — [link](https://arxiv.org/abs/2008.10365v1) | So sánh ARIMA, RF, SVR, MLP, GMDH, GRNN, LSTM, 1D-CNN. RF cho SMAPE tốt nhất; LSTM/CNN không khác RF có ý nghĩa thống kê (t-test) | Ủng hộ quyết định dùng RF/XGBoost và bỏ DL trong MVP, đồng thời dùng kiểm định thống kê |
| 2024 | **Chưa xác định được.** Ứng viên: *Statistical and AI Based Forecasting Approaches for Cash Demand Problem of ATMs* — [ResearchGate](https://www.researchgate.net/publication/377869851) (MILP quy mô lớn, phân rã bằng phân cụm, giải bằng branch-and-cut; năm chưa xác nhận) | — | Nếu đúng paper này: làm cơ sở cho cách dùng phân cụm ATM + MILP |

Các paper liên quan khác (tham khảo thêm): Ekinci et al. 2019 (prediction interval + robust LP, 98 ATM ở Istanbul — [link](https://link.springer.com/article/10.1007/s12351-019-00466-4)); *Replenishment and denomination mix of ATMs with dynamic forecast demands* (MIP + rolling horizon, XGBoost tốt nhất ở phần lớn trường hợp — [link](https://www.researchgate.net/publication/336562524)); Taieb et al. 2012 (so sánh chiến lược multi-step trên NN5, trích dẫn ngay trong header của file dữ liệu).

**Khoảng trống BTL nhắm tới:** Phần lớn các paper trên đánh giá dự báo bằng sai số, hoặc tối ưu với một dự báo cố định. Ít paper đo trực tiếp **chất lượng dự báo (WAPE) → chi phí vận hành** dưới cùng một policy (RQ3), có ràng buộc ngân sách và lead time tường minh.

## 4. Các quyết định thiết kế lớn (đã chọn mặc định, chờ bạn xác nhận)

**(a) Chiến lược multi-step**
1. Direct, 1 model global có feature `horizon`, lag tính theo `t0` → **mặc định**: 1 lần train, dữ liệu gấp 7, không có lỗi tích lũy.
2. Direct, 7 model riêng cho từng h: linh hoạt hơn nhưng train lâu gấp 7.
3. Recursive: lỗi tích lũy theo h, chỉ làm thêm cho XGBoost để so sánh nếu còn thời gian.

**(b) `scale_factor`**
1. ×10 → TB khoảng 184 triệu VND/ATM-ngày, TB theo ATM từ 78 đến 386 → **mặc định**. Mức này gần với ATM đông khách ở đô thị VN, và sức chứa K = 4–6 ngày nhu cầu (400–2 500 triệu) vẫn trong khoảng thực tế.
2. ×5: bài toán nhẹ hơn, nhưng ATM nhỏ chỉ khoảng 40 triệu/ngày.
3. ×20: mất thực tế, sức chứa vượt 4 tỷ.

Lưu ý: kết quả tối ưu chỉ phụ thuộc vào **tỷ lệ** giữa nhu cầu, ngân sách, sức chứa và chi phí, không phụ thuộc giá trị tuyệt đối. Vì vậy ngân sách được đặt bằng `budget_ratio` × nhu cầu ngày TB của mạng lưới chứ không phải một con số cố định. Như vậy tránh được trường hợp "ngân sách 100 triệu < nhu cầu 1 ATM".

**(c) Ngân sách**
1. `new_cash`: tổng tiền nạp thêm mỗi ngày ≤ B_t → **mặc định**, dễ giải thích (hạn mức xuất quỹ của chi nhánh).
2. `network_cash`: tổng tồn sau nạp ≤ B_t (hạn mức vốn nằm trong ATM).

**(d) Số 0 trong NN5:** coi là missing (khả năng là ATM ngừng hoạt động) → **mặc định**. Phương án khác là giữ nguyên số 0, nhưng như vậy model sẽ học cả sự cố ngừng máy như thể đó là nhu cầu.

**(e) Chia thời gian:** train 581 ngày (1996-03-18→1997-10-19) | validation 56 ngày (→1997-12-14) | backtest 84 ngày, 11 origin bước 7 ngày (→1998-03-08, có Giáng sinh 1997) | simulation_holdout 70 ngày (1998-03-09→05-17). Hạn chế: tập validation không có Giáng sinh; Giáng sinh trong train chỉ có năm 1996.

**(f) Mạng lưới 20 ATM:** chia 111 chuỗi thành 4 nhóm theo tứ phân vị CV, lấy ngẫu nhiên 5 ATM/nhóm với seed 42.

**(g) Chi phí (mô phỏng, đơn vị triệu VND):** h = 0.000164/triệu/ngày (6%/năm), p = 0.05/triệu thiếu hụt (p/h ≈ 305), f = 2/lượt. Lead time 1 ngày, 1 tổ áp tải 8 giờ/ngày, τ = 0.5–1.5 giờ/ATM.

## 5. Rủi ro

- Đơn vị và ngữ cảnh của NN5 chưa rõ, ATM ở Anh giai đoạn 1996–98 không đại diện cho Việt Nam. Sẽ ghi vào mục "Giả định & Hạn chế".
- Nhu cầu bị kiểm duyệt khi ATM hết tiền hoặc ngừng máy: dữ liệu quan sát được là lượng rút thực tế, không phải nhu cầu thật.
- Các tham số chi phí do mình tự đặt nên khoản tiết kiệm % chịu ảnh hưởng mạnh của chúng → bắt buộc làm heatmap độ nhạy.
- Chưa xác nhận được paper 2024.

## 6. Đã tạo ở M0

`config/simulation.yaml` (v1), `src/data/nn5_loader.py` (đọc TSF + điền chỉ bằng quá khứ + thống kê), `tests/test_imputation.py`, `requirements.txt`, `.gitignore`, khung thư mục theo §8.
