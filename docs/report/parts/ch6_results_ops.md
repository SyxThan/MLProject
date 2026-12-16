## Chương 6. Từ dự báo đến quyết định

Chương này trả lời RQ2 và RQ3. Mô phỏng chạy trên 70 ngày holdout, dùng mạng lưới 20 ATM (Mục 4.8), và lặp lại với 5 seed cho dữ liệu vận hành. Hai chính sách ROP (P2, P3) dùng tham số đã tinh chỉnh trên giai đoạn kiểm tra (Mục 6.1); bản cấu hình mặc định (P2d, P3d) được giữ lại để đối chiếu. **Mọi chi phí trong chương này là chi phí mô phỏng**, đơn vị mVND (triệu VND mô phỏng).

### 6.1 Tinh chỉnh đường cơ sở trước khi so sánh

Một so sánh công bằng đòi hỏi đường cơ sở cũng được tinh chỉnh như chính sách đề xuất. Vì vậy, trước khi chạy trên holdout, nhóm chọn tham số cho cả ROP lẫn P4 trên **giai đoạn kiểm tra** (78 ngày, 16/12/1997–03/03/1998), dùng dự báo backtest lập hằng ngày. Holdout không được dùng ở bước này.

- **ROP (P2, P3):** quét $z=\Phi^{-1}(q)$ với $q\in\{0.2;\,0.3;\,\dots;\,0.9;\,0.95;\,0.98;\,0.99\}$ và số ngày phủ $c\in\{2,\dots,6\}$ ($c\le T-L=6$), kịch bản S1, 5 seed. Chọn cấu hình có tổng chi phí trung bình nhỏ nhất.

- **P4:** quét phân vị lập kế hoạch $q\in\{0.5;\,0.6;\,0.7;\,0.8;\,0.9;\,0.95\}$ trên cùng giai đoạn (S1, 2 seed trên Kaggle, sau đó kiểm tra lại với 5 seed), để kiểm tra giá trị $q=0.9$ đã đặt từ trước.

| **Chính sách** | **$z$ ($q$)** | **$c$ (ngày)** | **Chi phí** | **Phục vụ (%)** | **ATM-ngày thiếu** | **Nhàn rỗi TB** | **Chi phí mặc định** | **Giảm (%)** |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| P2 | $-0.25$ (0.4) | 6 | 1 405.3 | 96.95 | 60.2 | 9 003 | 1 531.0 | 8.2 |
| P3 | $-0.52$ (0.3) | 6 | 1 369.3 | 97.29 | 51.0 | 8 880 | 1 445.0 | 5.2 |

**Bảng 6.1.** Cấu hình ROP tốt nhất trên giai đoạn kiểm tra (S1, trung bình 5 seed). “Chi phí mặc định” là chi phí với $z=1.645$, $c=4$ trên cùng giai đoạn.

| $q$ | **Chi phí** | **Phục vụ (%)** | **ATM-ngày thiếu** | **Nhàn rỗi TB** | **Số lượt** |
|:--:|:--:|:--:|:--:|:--:|:--:|
| 0.5 | 1 424.3 | 97.69 | 126.5 | 5 510 | 509.5 |
| 0.6 | 1 357.6 | 98.18 | 104.5 | 5 734 | 510.5 |
| 0.7 | 1 320.9 | 98.34 | 84.5 | 5 956 | 502.0 |
| 0.8 | 1 273.8 | 98.70 | 63.5 | 6 163 | 503.5 |
| **0.9** | **1 254.1** | 98.92 | 42.0 | 6 761 | 505.5 |
| 0.95 | 1 267.3 | 98.93 | 32.5 | 7 410 | 508.5 |

**Bảng 6.2.** Kiểm tra phân vị lập kế hoạch $q$ của P4 trên giai đoạn kiểm tra (S1, trung bình 2 seed trên Kaggle).

**Bảng 6.2b.** Chạy lại với 5 seed như khi tinh chỉnh ROP, trên máy cá nhân (`m6_p4_q_5seeds.csv`).

| $q$ | Chi phí (TB ± độ lệch chuẩn) | Số seed tốt nhất |
|---|---|---|
| 0.5 | 1 423.2 ± 31.2 | 0/5 |
| 0.6 | 1 360.0 ± 36.0 | 0/5 |
| 0.7 | 1 315.4 ± 27.8 | 0/5 |
| 0.8 | 1 280.8 ± 26.4 | 0/5 |
| **0.9** | **1 239.3 ± 21.1** | **4/5** |
| 0.95 | 1 254.5 ± 38.5 | 1/5 |

Ba điểm đáng chú ý:

- Cả hai ROP đều chọn số ngày phủ lớn nhất ($c=6$) và hệ số an toàn *âm*. Nghĩa là ROP tốt nhất nạp thưa, mỗi lần nạp cho nhiều ngày, nhưng chấp nhận dự trữ thấp hơn trung bình. Với $f=2$ và $p/c_h\approx300$, bớt một lượt áp tải có lợi hơn giữ thêm dự trữ.

- Tinh chỉnh giảm chi phí của ROP trên giai đoạn này 8.2% (P2) và 5.2% (P3) so với cấu hình mặc định.

- Với P4, $q=0.9$ cho chi phí thấp nhất (1 254.1 với 2 seed). Chạy lại với 5 seed, $q=0.9$ vẫn rẻ nhất (1 239.3 ± 21.1) và tốt nhất ở 4/5 seed; $q=0.95$ tốt nhất ở seed còn lại nhưng trung bình đắt hơn 15.3 khi ghép cặp theo seed. Giá trị đặt từ trước vì vậy được giữ nguyên mà không cần nhìn holdout. Trên cùng giai đoạn, P4 rẻ hơn P3 đã tinh chỉnh 8.4% và P2 đã tinh chỉnh 10.8%. Đây là so sánh trên chính dữ liệu dùng để tinh chỉnh nên chỉ mang tính tham khảo. Kết quả trên holdout ở mục sau mới là kết quả chính.

### 6.2 RQ2: so sánh các chính sách tiếp quỹ

| **Kịch bản** | **P1** | **ROP mặc định** – **P2d** | **ROP mặc định** – **P3d** | **Đã tinh chỉnh / đề xuất** – **P2** | **Đã tinh chỉnh / đề xuất** – **P3** | **Đã tinh chỉnh / đề xuất** – **P4** | **P\* (tham chiếu)** |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| S1 – Bình thường | 1 601.6 | 1 152.1 | 1 099.4 | **990.1** | 994.7 | 1 014.1 | 895.5 |
| S2 – Nhu cầu +20% | 2 990.8 | 1 741.5 | 1 729.0 | 1 862.0 | 1 827.6 | **1 696.8** | 1 540.2 |
| S3 – Đột biến | 1 680.1 | 1 162.1 | 1 116.0 | 1 013.1 | **1 003.0** | 1 026.7 | 902.5 |
| S4 – Ngân sách −30% | 3 625.2 | 2 960.1 | 3 003.4 | 3 079.2 | 3 059.6 | **2 917.4** | 2 978.6 |
| S5 – Thời gian giao 2 ngày | 2 082.7 | 1 180.9 | 1 138.4 | 1 036.7 | **1 029.7** | 1 075.6 | 907.2 |
| S6 – Tối đa 5 lượt/ngày | 2 777.9 | 1 246.8 | 1 247.2 | 1 264.6 | 1 232.7 | **1 109.7** | 952.8 |

**Bảng 6.3.** Tổng chi phí mô phỏng trên 70 ngày holdout (mVND, trung bình 5 seed). Số in đậm là chi phí thấp nhất trong các chính sách khả thi (không tính P\*).

| **Kịch bản** | **Mức phục vụ (%)** – **P2** | **Mức phục vụ (%)** – **P3** | **Mức phục vụ (%)** – **P4** | **Chênh lệch chi phí của P4 so với** – **P2** | **Chênh lệch chi phí của P4 so với** – **P3** | **Chênh lệch chi phí của P4 so với** – **P2d** |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| S1 | 99.53 | 99.61 | 99.77 | +2.4 ± 1.1% | +2.0 ± 1.7% | −11.9 ± 2.2% |
| S2 | 94.20 | 94.45 | 95.63 | −8.8 ± 2.3% | −6.9 ± 6.0% | −2.4 ± 4.9% |
| S3 | 99.42 | 99.58 | 99.70 | +1.4 ± 1.4% | +2.4 ± 1.1% | −11.6 ± 2.7% |
| S4 | 81.59 | 81.71 | 82.82 | −5.3 ± 0.7% | −4.6 ± 0.5% | −1.4 ± 0.9% |
| S5 | 99.27 | 99.48 | 99.65 | +3.8 ± 2.1% | +4.5 ± 2.7% | −8.8 ± 2.6% |
| S6 | 96.27 | 96.55 | 97.57 | −12.0 ± 4.5% | −10.0 ± 2.2% | −10.9 ± 3.5% |

**Bảng 6.4.** Mức phục vụ và chênh lệch chi phí của P4, so theo cặp trên từng seed (trung bình ± độ lệch chuẩn). Giá trị âm: P4 rẻ hơn.

**Nhận xét chính** (Bảng 6.3, Bảng 6.4):

- **Khi tài nguyên dư (S1, S3, S5), ROP đã tinh chỉnh rẻ hơn P4 một chút**, khoảng 1.4–4.5%. Ở S1, P4 đắt hơn P2 2.4 ± 1.1%. Đổi lại, P4 có mức phục vụ cao hơn ở cả ba kịch bản và giữ ít tiền nhàn rỗi hơn P2 từ 12% đến 19% (S1: 7 292 so với 9 008 mVND).

- **Khi tài nguyên chung bị bó (S2, S4, S6), P4 rẻ nhất.** P4 rẻ hơn P2 đã tinh chỉnh 5.3–12.0% và rẻ hơn P3 đã tinh chỉnh 4.6–10.0%, đồng thời phục vụ tốt hơn (ví dụ S6: 97.57% so với 96.27%). Ở ba kịch bản này, ngân sách, số lượt áp tải hoặc lượng tiền phải chia cho các ATM trở thành nút thắt. ROP ra quyết định riêng cho từng ATM nên không phân bổ được tài nguyên chung, còn MILP thì có.

- **ROP tinh chỉnh không bền khi điều kiện thay đổi.** Tham số chọn ở điều kiện bình thường ($z$ âm) làm ROP thiếu dự trữ khi nhu cầu tăng: ở S2, P2 đã tinh chỉnh còn đắt hơn P2d 6.9% (1 862.0 so với 1 741.5) và phục vụ kém hơn (94.20% so với 95.29%). P4 giữ nguyên $q=0.9$ ở mọi kịch bản mà không gặp vấn đề này.

- **So với ROP mặc định, P4 rẻ hơn ở cả 6 kịch bản** (1.4–11.9% so với P2d). Tuy vậy, phần lớn mức chênh 11.9% ở S1 đến từ việc ROP mặc định chưa được tinh chỉnh: riêng việc tinh chỉnh đã giảm chi phí của P2 ở S1 14.1% (1 152.1 → 990.1) và của P3 9.5%.

- **Đóng góp của dự báo phụ thuộc tầng quyết định.** Với ROP mặc định, thay dự báo trung bình cùng thứ bằng XGBoost giảm chi phí 4.6% (P2d → P3d). Với ROP đã tinh chỉnh, hai dự báo cho chi phí gần như bằng nhau (990.1 so với 994.7). Trong khi đó, với cùng tầng MILP, XGBoost rẻ hơn dự báo trung bình cùng thứ 3.1% (1 006.0 so với 1 038.1, Bảng 6.9).

![Hình 6.1](../../reports/figures/m4_policy_comparison.png)
**Hình 6.1.** Chi phí và mức phục vụ của năm chính sách trong sáu kịch bản (trung bình 5 seed; P2, P3 là ROP đã tinh chỉnh).

#### Cơ cấu chi phí

| **Chính sách** | **Giữ tiền** | **Thiếu tiền** | **Cố định (lượt)** | **Tổng** | **Số lượt** | **ATM-ngày thiếu** | **Tiền nhàn rỗi TB** |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| P1 | 94.8 | 572.9 | 934.0 | 1 601.6 | 467.0 | 94.0 | 8 255 |
| P2d | 116.9 | 23.6 | 1 011.6 | 1 152.1 | 505.8 | 9.2 | 10 182 |
| P2 | 103.4 | 62.7 | 824.0 | 990.1 | 412.0 | 20.2 | 9 008 |
| P3 | 104.7 | 52.4 | 837.6 | 994.7 | 418.8 | 18.8 | 9 117 |
| **P4** | 83.7 | 30.8 | 899.6 | 1 014.1 | 449.8 | 15.4 | 7 292 |
| P\* | 60.2 | 5.7 | 829.6 | 895.5 | 414.8 | 8.8 | 5 240 |

**Bảng 6.5.** Cơ cấu chi phí ở kịch bản S1 (mVND, trung bình 5 seed).

Bảng 6.5 cho thấy P4 và ROP đã tinh chỉnh đi theo hai hướng khác nhau. So với P2, P4:

- **giữ ít tiền hơn:** tiền nhàn rỗi 7 292 so với 9 008 mVND (ít hơn 19%), chi phí giữ tiền thấp hơn 19.7 mVND;

- **thiếu tiền ít hơn:** 15.4 so với 20.2 ATM-ngày, chi phí thiếu tiền thấp hơn 31.9 mVND;

- **nhưng đi nhiều lượt hơn:** 449.8 so với 412.0 lượt, chi phí cố định cao hơn 75.6 mVND.

Chi phí cố định chiếm khoảng 89% tổng chi phí của P4, nên khoản tăng 75.6 mVND lớn hơn tổng hai khoản tiết kiệm (51.6 mVND), và P4 đắt hơn P2 khoảng 24 mVND. ROP đã tinh chỉnh chọn $c=6$ để nạp thưa nhất có thể. Một giả thuyết, chưa được kiểm chứng, là MILP cuốn chiếu tầm 7 ngày không gán giá trị cho tồn quỹ cuối tầm, nên ít khi nạp cho nhiều ngày như vậy.

So sánh P2d với P2 cho thấy tinh chỉnh ROP chủ yếu là **giảm số lượt** (505.8 → 412.0), chấp nhận thiếu tiền nhiều hơn (9.2 → 20.2 ATM-ngày). Chính sách P1 (chia đều ngân sách) cho thấy cái giá của việc *không* dùng dự báo: chi phí thiếu tiền lên tới 572.9 mVND.

![Hình 6.2](../../reports/figures/m4_daily_cash_S1.png)
**Hình 6.2.** Tồn quỹ toàn mạng lưới theo ngày của các chính sách ở kịch bản S1 (một seed).

#### P\* và chất lượng lời giải MILP

**P\* không phải cận dưới tuyệt đối.** Ở S4, P4 rẻ hơn P\* 2.05 ± 0.80%. Có hai lý do:

1.  P\* chỉ nhìn trước 7 ngày, nên vẫn là một chính sách cuốn chiếu chứ không phải tối ưu trên toàn bộ 70 ngày.

2.  Khi ngân sách bị siết, 78.3% số lần giải của P\* chạm giới hạn thời gian 3 giây, với gap trung bình 2.95% (Bảng 6.6).

Vì vậy P\* chỉ nên đọc là mức tham chiếu “dự báo hoàn hảo”, không phải tối ưu toàn cục.

| **Kịch bản** | **P4** – **Giây/lần** | **P4** – **% chạm giới hạn** | **P4** – **Gap (%)** | **P\*** – **Giây/lần** | **P\*** – **% chạm giới hạn** | **P\*** – **Gap (%)** |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| S1 | 1.67 | 16.0 | 0.95 | 1.37 | 9.7 | 0.76 |
| S2 | 2.93 | 88.0 | 5.27 | 2.86 | 84.0 | 3.85 |
| S3 | 1.68 | 16.6 | 1.12 | 1.33 | 6.6 | 0.74 |
| S4 | 2.61 | 58.0 | 2.49 | 2.87 | 78.3 | 2.95 |
| S5 | 1.60 | 17.7 | 1.16 | 1.26 | 9.9 | 0.80 |
| S6 | 2.58 | 62.6 | 5.94 | 1.55 | 18.6 | 1.47 |

**Bảng 6.6.** Thời gian giải MILP (HiGHS, giới hạn 3 giây, gap mục tiêu 2%) và tỷ lệ lần giải chạm giới hạn thời gian.

Ở các kịch bản bị bó (S2, S4, S6), bài toán khó hơn rõ rệt: phần lớn lần giải dừng ở giới hạn thời gian với gap 2.5–5.9%. Dù lời giải chưa tối ưu, đây lại chính là những kịch bản P4 có lợi thế lớn nhất so với ROP. Giới hạn thời gian giải cũng là lý do nhóm ghi nhận sai số mô phỏng khoảng $\pm1\%$ giữa các lần chạy.

### 6.3 Phân tích độ nhạy theo tham số chi phí

Các tham số chi phí do nhóm đặt, nên cần kiểm tra kết luận có phụ thuộc vào chúng hay không. Phân tích chạy trên lưới $p/c_h\in\{50.100.300.1000.3000\}$ $\times$ $f\in\{0.5;\,1;\,2;\,4;\,8\}$, ở kịch bản S1 với 1 seed. Ở **mỗi ô**, P2 được tinh chỉnh lại ($z$ và $c$) trên giai đoạn kiểm tra theo đúng quy trình ở Mục 6.1; P4 giữ $q=0.9$.

| $p/c_h$ / $f$ | **0.5** | **1** | **2** | **4** | **8** |
|:--:|:--:|:--:|:--:|:--:|:--:|
| 50 | 3.00 (16.68) | −0.96 (17.44) | 2.22 (22.40) | 12.49 (31.80) | 33.94 (49.03) |
| 100 | 3.21 (13.74) | 0.21 (13.69) | −2.21 (16.37) | 1.80 (22.18) | 12.58 (31.96) |
| **300** | 14.45 (12.90) | 9.44 (11.20) | **−0.96 (10.15)** | −7.35 (10.83) | −2.25 (17.65) |
| 1000 | 1.07 (8.61) | 4.19 (5.34) | 6.89 (6.89) | 5.44 (7.73) | −2.06 (9.17) |
| 3000 | −42.28 (−8.00) | −13.98 (2.47) | 3.94 (9.17) | 4.07 (2.84) | 5.72 (5.72) |

**Bảng 6.7.** Mức tiết kiệm (%) của P4 so với P2 đã tinh chỉnh lại theo từng ô; trong ngoặc là mức tiết kiệm so với P2d ($z=1.645$, $c=4$). S1, 1 seed. Ô in đậm là cấu hình mặc định; giá trị âm: P4 đắt hơn.

- So với ROP đã tinh chỉnh theo từng ô, P4 rẻ hơn ở **17/25 tổ hợp**. So với ROP mặc định, con số này là 24/25. Như vậy, nếu chỉ so với ROP mặc định, ta sẽ đánh giá quá cao lợi thế của P4.

- Lợi thế của P4 lớn nhất khi chi phí cố định cao và thiếu tiền tương đối rẻ ($p/c_h=50$, $f=8$: 33.9%). Khi đó, việc sắp xếp lượt áp tải cho cả mạng lưới quan trọng hơn dự trữ của từng ATM.

- P4 đắt hơn rõ khi thiếu tiền rất đắt và mỗi lượt áp tải rẻ ($p/c_h=3000$, $f\le1$: −42.3% và −14.0%). Ở các ô này, ROP tinh chỉnh chọn $z=2.33$ ($q=0.99$) và $c=2$, tức nạp thường xuyên với dự trữ cao, trong khi P4 vẫn giữ $q=0.9$. So sánh này vì vậy có lợi cho P2: P2 được tinh chỉnh ở từng ô, còn $q$ của P4 thì không.

- Ở hàng mặc định $p/c_h=300$, kết quả đổi chiều theo $f$ (từ −7.35% đến 14.45%), nhất quán với kết quả 5 seed ở S1 (P4 đắt hơn P2 2.4%).

- **Cảnh báo.** Với $p/c_h=50$ và $f=8$, mức phục vụ của P4 tụt còn 26.0%. Khi thiếu tiền gần như “miễn phí” so với một chuyến áp tải, tối ưu chi phí thuần túy sẽ chọn không phục vụ. Trong thực tế, cần thêm **ràng buộc mức phục vụ tối thiểu**, hoặc đặt $p$ phản ánh đúng chi phí uy tín của ngân hàng.

![Hình 6.3](../../reports/figures/m4_sensitivity_heatmaps.png)
**Hình 6.3.** Bản đồ nhiệt độ nhạy: chi phí P4, mức phục vụ P4 và mức tiết kiệm so với P2 đã tinh chỉnh lại theo từng ô ($p/c_h$, $f$).

#### Đánh đổi theo phân vị lập kế hoạch

| $q$ | **P4 (MILP)** – **Phục vụ (%)** | **P4 (MILP)** – **Nhàn rỗi** | **P4 (MILP)** – **Chi phí** | **P4 (MILP)** – **ATM-ngày thiếu** | **P3 (ROP, $c=6$)** – **Phục vụ (%)** | **P3 (ROP, $c=6$)** – **Nhàn rỗi** | **P3 (ROP, $c=6$)** – **Chi phí** |
|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 0.5 | 98.83 | 5 818 | 1 138.1 | 85.5 | 99.77 | 9 329 | 1 015.9 |
| 0.6 | 99.26 | 6 040 | 1 080.5 | 65.5 | 99.82 | 9 428 | 1 034.6 |
| 0.7 | 99.30 | 6 138 | 1 063.9 | 60.0 | 99.78 | 9 533 | 1 057.3 |
| 0.8 | 99.58 | 6 551 | 1 023.0 | 33.5 | 99.82 | 9 679 | 1 070.9 |
| **0.9** | 99.81 | 7 129 | **1 018.7** | 16.0 | 99.90 | 9 843 | 1 089.3 |
| 0.95 | 99.91 | 7 898 | 1 025.0 | 5.0 | 99.90 | 9 901 | 1 104.8 |

**Bảng 6.8.** Đánh đổi theo phân vị lập kế hoạch $q$ trên holdout (S1, trung bình 2 seed; tiền nhàn rỗi trung bình toàn mạng, mVND). P3 dùng $z=\Phi^{-1}(q)$ và số ngày phủ đã tinh chỉnh $c=6$.

Bảng 6.8 và Hình 6.4 (trái) chỉ mang tính minh họa, vì $q$ đã được chọn trên giai đoạn kiểm tra (Bảng 6.2):

- Với P4, tăng $q$ từ 0.5 lên 0.95 tạo ra một đường đánh đổi rõ ràng: mức phục vụ tăng từ 98.83% lên 99.91%, đổi lại tiền nhàn rỗi tăng từ 5 818 lên 7 898 mVND.

- Chi phí của P4 thấp nhất ở $q=0.9$ (1 018.7), trùng với giá trị chọn trên giai đoạn kiểm tra. Về lý thuyết, phân vị tối ưu của bài toán newsvendor là $p/(p+c_h)$, rất gần 1 khi $p/c_h\approx300$; nhưng chi phí cố định $f$ kéo phân vị tối ưu thực tế xuống thấp hơn.

- Với P3, chi phí tăng đều theo $q$ (1 015.9 ở $q=0.5$ lên 1 104.8 ở $q=0.95$) trong khi mức phục vụ gần như không đổi (99.77–99.90%). Điều này khớp với việc ROP tinh chỉnh chọn $q=0.3$.

- P4 ở $q=0.9$ và P3 ở $q=0.5$ có chi phí xấp xỉ nhau (1 018.7 so với 1 015.9) và mức phục vụ gần bằng nhau, nhưng P4 giữ ít tiền nhàn rỗi hơn khoảng 24% (7 129 so với 9 329 mVND).

### 6.4 Phân bổ ngân sách một kỳ

Bài toán phân bổ cho một ngày (ngày đầu holdout, nhu cầu lấy theo phân vị 0.9 của 3 ngày tới) được quét theo mức ngân sách $B$, tính theo tỷ lệ của ngân sách mặc định $B_0=4\,419$ mVND (bằng 1.25 lần nhu cầu trung bình mỗi ngày của mạng lưới trong giai đoạn huấn luyện):

- Khi $B=0$, không ATM nào được nạp và nhu cầu không đáp ứng kỳ vọng là 1 685.5 mVND.

- Khi $B$ bằng 25% $B_0$ (1 105 mVND), ngân sách là ràng buộc chặt: chỉ 5 ATM được nạp và nhu cầu không đáp ứng kỳ vọng còn 580.6 mVND. Giá trị biên của ngân sách, ước lượng bằng sai phân hữu hạn của giá trị tối ưu, là $-0.03$: mỗi mVND ngân sách thêm giảm hàm mục tiêu 0.03.

- Từ 50% $B_0$ (2 210 mVND) trở lên, ngân sách không còn chặt: cả 12 ATM cần nạp đều được nạp (tổng 1 685.5 mVND), và nhu cầu không đáp ứng kỳ vọng bằng 0.

Trong ngày đầu, tổng lượng cần nạp chỉ khoảng 38% $B_0$, nên ngân sách mặc định còn dư nhiều. Ở mô phỏng nhiều ngày, ngân sách của S4 ($0.7B_0\approx3\,093$ mVND) thấp hơn nhu cầu trung bình của giai đoạn holdout (3 806 mVND/ngày), nên ngân sách trở thành nút thắt và mức phục vụ của mọi chính sách giảm còn khoảng 82–83%. Đây cũng là kịch bản mà khả năng phân bổ ngân sách chung của MILP phát huy tác dụng (Mục 6.2).

### 6.5 RQ3: chất lượng dự báo chuyển thành chất lượng quyết định

#### Thiết kế thí nghiệm 2$\times$<!-- -->2

Giữ nguyên chính sách P4 và kịch bản S1 (5 seed, giới hạn giải 6 giây), chỉ thay **nguồn dự báo**. Mỗi nguồn được chạy theo hai cách:

- **Phần dư riêng (own):** kịch bản sai số được dựng từ phần dư của chính mô hình đó. Cách này phản ánh cả dự báo điểm lẫn mô hình bất định đi kèm.

- **Phần dư chung (shared):** mọi nguồn dùng chung phần dư của XGBoost. Cách này cô lập ảnh hưởng của **riêng dự báo điểm**.

| **Nguồn dự báo** | **WAPE holdout (%)** | **Phần dư riêng** – **Chi phí** | **Phần dư riêng** – **Phục vụ (%)** | **Phần dư riêng** – **ATM-ngày thiếu** | **Phần dư chung (XGBoost)** – **Chi phí** | **Phần dư chung (XGBoost)** – **ATM-ngày thiếu** |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| Dự báo hoàn hảo | 0.00 | 899.2 ± 17.8 | 99.96 | 9.4 | – | – |
| **XGBoost** | 16.14 | **1 006.0 ± 25.3** | 99.80 | 12.4 | 1 004.0 | 14.4 |
| Tổ hợp XGB + LSTM | 16.38 | 1 014.3 ± 29.6 | 99.77 | 14.4 | 1 010.8 | 15.8 |
| Random Forest | 16.51 | 1 013.8 ± 35.9 | 99.78 | 15.8 | 1 005.4 | 17.4 |
| TCN | 16.80 | 1 017.6 ± 20.4 | 99.82 | 13.8 | 1 010.8 | 14.4 |
| LSTM | 17.76 | 1 032.4 ± 18.2 | 99.76 | 14.8 | 1 011.7 | 21.6 |
| TB 8 tuần cùng thứ | 17.99 | 1 038.1 ± 27.1 | 99.87 | 7.0 | 1 033.9 | 33.4 |
| Ridge | 18.70 | 1 045.8 ± 22.1 | 99.83 | 10.6 | 1 045.2 | 29.0 |
| Seasonal Naive | 24.09 | 1 128.3 ± 27.2 | 99.29 | 25.8 | 1 118.0 | 41.0 |

**Bảng 6.9.** RQ3: tổng chi phí của P4 ở S1 theo nguồn dự báo (mVND, trung bình ± độ lệch chuẩn qua 5 seed). WAPE tính trên mạng lưới 20 ATM trong 70 ngày holdout.

![Hình 6.4](../../reports/figures/m4_tradeoff_rq3.png)
**Hình 6.4.** Trái: đánh đổi mức phục vụ và tiền nhàn rỗi theo phân vị $q$. Phải: WAPE trên holdout so với tổng chi phí của P4 cho từng nguồn dự báo.

#### Kết quả

1.  **Với phần dư riêng, chi phí tăng gần như đơn điệu theo WAPE.** Hệ số Spearman bằng 0.98 (cả khi tính và khi bỏ dự báo hoàn hảo), Pearson bằng 0.96 (Hình 6.4, phải). Cặp duy nhất đảo thứ tự là tổ hợp XGB + LSTM và Random Forest, chênh nhau 0.5 mVND, rất nhỏ so với độ lệch chuẩn giữa các seed.

    - Đổi từ Seasonal Naive sang XGBoost giảm chi phí 10.8%.

    - Đổi từ XGBoost sang dự báo hoàn hảo giảm thêm 10.6%. Đây là **giá trị còn lại của thông tin**: phần chi phí mà một dự báo tốt hơn vẫn còn có thể cắt giảm.

2.  **Dự báo điểm quan trọng khi khoảng cách chất lượng lớn.** Với phần dư chung, chênh lệch chi phí giữa Seasonal Naive và XGBoost vẫn là 114 mVND (10.2% chi phí của Naive), gần bằng mức 122 mVND (10.8%) ở thiết kế phần dư riêng. Hệ số Spearman giữa WAPE và chi phí ở thiết kế này là 0.93.

3.  **Giữa các mô hình tốt, khác biệt WAPE nhỏ không còn phân biệt được ở tầng quyết định.**

    - Năm mô hình XGBoost, tổ hợp, RF, TCN và LSTM có WAPE trong khoảng 16.1–17.8%.

    - Với phần dư chung, chi phí của chúng nằm trong khoảng 1 004.0–1 011.7, tức chênh nhau tối đa 7.7 mVND, nhỏ hơn độ lệch chuẩn giữa các seed của từng mô hình.

    - Riêng LSTM, chi phí giảm từ 1 032.4 xuống 1 011.7 khi chuyển sang phần dư chung. Như vậy phần chi phí thêm của LSTM ở thiết kế phần dư riêng chủ yếu đến từ **phân phối sai số** của nó, không phải từ dự báo điểm.

4.  **Mô hình bất định phải khớp với mô hình dự báo.**

    - Khi dự báo trung bình cùng thứ dùng phân phối sai số của XGBoost (hẹp hơn nhiều so với sai số thật của nó), số ATM-ngày thiếu tiền tăng từ 7.0 lên 33.4, và mức phục vụ giảm từ 99.87% xuống 99.53%.

    - Chi phí tổng lại *giảm* nhẹ (1 038.1 → 1 033.9), chỉ vì với $p/c_h\approx300$ thì thiếu tiền tương đối rẻ.

    - Đây là bằng chứng rằng **dải dự báo phải được hiệu chỉnh trên chính mô hình sinh ra nó**, đúng như lập luận của conformal ở Mục 5.7.

#### Trả lời RQ3

Chất lượng dự báo chuyển thành chất lượng quyết định theo hai tầng:

- Ở **khoảng cách lớn** (mô hình cơ sở so với học máy), dự báo điểm tốt hơn giảm chi phí đáng kể, khoảng 10–11%, và quan hệ gần như đơn điệu.

- Ở **khoảng cách nhỏ** (giữa các mô hình tốt, chênh nhau dưới 2 điểm WAPE), tầng quyết định không phân biệt được các dự báo điểm. Khi đó, độ chính xác của *phân phối sai số* quan trọng ngang hoặc hơn WAPE.

Giá trị của dự báo còn phụ thuộc tầng quyết định dùng nó: với MILP, XGBoost rẻ hơn dự báo trung bình cùng thứ 3.1%, nhưng với ROP đã tinh chỉnh thì hai dự báo cho chi phí gần như bằng nhau (Mục 6.2). Hệ quả thực tiễn: khi chọn mô hình cho hệ thống tiếp quỹ, không nên chỉ tối ưu WAPE. Cần đánh giá cùng lúc độ chính xác điểm và độ hiệu chỉnh của dải dự báo, rồi kiểm chứng bằng mô phỏng chi phí với chính sách sẽ dùng.
