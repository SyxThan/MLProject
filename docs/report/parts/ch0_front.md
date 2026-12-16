# Xây dựng hệ thống dự báo nhu cầu tiền mặt và tối ưu hóa phân bổ nguồn tiền cho mạng lưới ATM sử dụng Machine Learning

*ML-Based ATM Cash Demand Forecasting and Budget-Constrained Cash Allocation Optimization*

Bài tập lớn môn Học máy — Giảng viên: TS. Nguyễn Xuân Đức — Học viện Công nghệ Bưu chính Viễn thông

Nhóm thực hiện: ……………………………… Ngày nộp: ……………

> **Về số liệu.** Mọi con số trong báo cáo được sinh từ code. Tám notebook (`01`, `02`, `03`, `03b`, `03c`, `03d`, `04a`, `04b`) được chạy trên Kaggle; notebook `05` (kiểm tra tổng quát hóa) được thêm sau phản biện và chạy trên máy cá nhân. Kết quả lưu ở `reports/tables/`, và bảng tổng hợp đầy đủ được sinh tự động vào `docs/KetQua_Kaggle.md`. Dữ liệu nhu cầu là dữ liệu thật (NN5). Dữ liệu vận hành (sức chứa, tồn quỹ, chi phí, năng lực áp tải) là **mô phỏng**, đơn vị "triệu VND mô phỏng" (mVND), không phải số liệu ngân hàng thật.

## Tóm tắt

Đề tài xây dựng chuỗi **dự báo → phân bổ → tiếp quỹ → chi phí/mức phục vụ** cho mạng lưới ATM trên bộ dữ liệu NN5 (111 ATM tại Anh, 791 ngày).

**Phần học máy:**
- Bài toán hồi quy dự báo nhu cầu 1–7 ngày tới, theo chiến lược Direct, không rò rỉ dữ liệu.
- So sánh trong cùng một khung đánh giá:
  - toàn bộ các mô hình hồi quy của môn học: hồi quy tuyến tính, Ridge, KNN, cây quyết định, SVR, Random Forest;
  - XGBoost;
  - hai mô hình thống kê: SARIMA, ETS;
  - hai mô hình học sâu ngoài chương trình: LSTM, TCN.
- Siêu tham số được chọn bằng kiểm định chéo theo thời gian (4 fold).
- Mô hình tốt nhất là XGBoost, với WAPE 16.10% trên tập kiểm tra, so với 30.68% của mô hình cơ sở Seasonal Naive. XGBoost tốt hơn có ý nghĩa thống kê (sau hiệu chỉnh Holm) so với mọi mô hình của học phần và các mô hình cơ sở; khác biệt với TCN và tổ hợp XGBoost + LSTM không có ý nghĩa thống kê.
- TCN đạt WAPE 18.01%, kém XGBoost nhưng khác biệt không còn ý nghĩa sau hiệu chỉnh. Trên 5 ngày gốc không chịu ảnh hưởng của Giáng sinh, TCN ngang XGBoost (14.02% so với 14.25%); góc nhìn này được đặt ra sau khi xem kết quả và không có kiểm định.
- Bài toán phân lớp phụ "ngày nhu cầu đột biến" minh họa nghịch lý accuracy. Random Forest đạt PR-AUC 0.654; mô hình luôn đoán lớp đa số đạt accuracy 85.8% nhưng không bắt được ngày đột biến nào.

**Phần ra quyết định:**
- Dự báo XGBoost cùng các kịch bản sai số được đưa vào một MILP lập kế hoạch cuốn chiếu.
- Khi đường cơ sở ROP được tinh chỉnh trên giai đoạn kiểm tra, chính sách này không rẻ nhất ở kịch bản cơ sở (đắt hơn ROP 2.4 ± 1.1%), nhưng phục vụ tốt hơn và giữ ít hơn 19% tiền nhàn rỗi. Khi tài nguyên chung bị bó (nhu cầu +20%, ngân sách −30%, giới hạn số lượt), chính sách này rẻ nhất, thấp hơn ROP đã tinh chỉnh 5.3–12.0%.
- Thí nghiệm 2×2 cho thấy chi phí tăng gần như đơn điệu theo WAPE (Spearman 0.98) khi mỗi mô hình dùng phân phối sai số của chính nó.

## Bảng thuật ngữ và ký hiệu

Quy ước: lần đầu xuất hiện ghi "thuật ngữ tiếng Việt (English)", sau đó chỉ dùng tiếng Việt. Từ "kiểm định" chỉ dùng cho **kiểm định thống kê**.

| Tiếng Anh | Trong báo cáo |
|---|---|
| train / validation / test set | tập huấn luyện / tập xác thực / tập kiểm tra |
| feature, hyperparameter | đặc trưng, siêu tham số |
| overfitting / underfitting | quá khớp / chưa khớp |
| cross-validation (CV) | kiểm định chéo |
| early stopping | dừng sớm |
| baseline | mô hình cơ sở |
| leakage | rò rỉ dữ liệu |
| rolling-origin backtest | kiểm tra ngược với ngày gốc trượt |
| origin, horizon | ngày gốc $t_0$, tầm dự báo $h$ |
| pinball loss, coverage | mất mát phân vị, độ phủ |
| service level | mức phục vụ |
| rolling horizon | kế hoạch cuốn chiếu |
| oracle | dự báo hoàn hảo |

| Ký hiệu | Ý nghĩa |
|---|---|
| $y_{i,t}$, $\hat y_{i,t}$ | nhu cầu thật và nhu cầu dự báo của ATM $i$, ngày $t$ |
| $t_0$, $h$ | ngày gốc (ngày cuối có dữ liệu) và tầm dự báo, $h = 1..7$ |
| $s_{i,t_0}$ | mức chuẩn hóa: trung bình 28 ngày quá khứ của ATM $i$ |
| $K_i$, $I_i$ | sức chứa và tồn quỹ của ATM $i$ |
| $x_i$ / $r_{ik}$, $u_i$ | lượng nạp; nhu cầu không được đáp ứng |
| $p$, $h$, $f$ | chi phí thiếu tiền, chi phí giữ tiền (mỗi mVND·ngày), chi phí cố định mỗi lượt |
| $B$, $L$, $q$ | ngân sách xuất quỹ mỗi ngày, thời gian giao (ngày), phân vị lập kế hoạch |

---
