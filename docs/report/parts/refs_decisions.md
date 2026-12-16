## Tài liệu tham khảo

*Các mục [7]–[10] mới được đối chiếu ở mức tóm tắt (abstract). Nhóm cần đọc toàn văn trước khi trích dẫn số liệu cụ thể từ các bài này.*

[1] C. M. Bishop, *Pattern Recognition and Machine Learning*. Springer, 2006.
[2] G. James, D. Witten, T. Hastie, R. Tibshirani, *An Introduction to Statistical Learning*. Springer, 2013.
[3] K. P. Murphy, *Machine Learning: A Probabilistic Perspective*. MIT Press, 2012.
[4] Nguyễn Xuân Đức, *Bài giảng Học máy* (Slide 1–7, Đánh giá mô hình), Học viện Công nghệ Bưu chính Viễn thông.
[5] R. Godahewa, C. Bergmeir, G. I. Webb, R. J. Hyndman, P. Montero-Manso, "Monash Time Series Forecasting Archive", *NeurIPS Datasets and Benchmarks*, 2021. arXiv:2105.06643.
[6] S. Ben Taieb, G. Bontempi, A. F. Atiya, A. Sorjamaa, "A review and comparison of strategies for multi-step ahead time series forecasting based on the NN5 forecasting competition", *Expert Systems with Applications* 39(8):7067–7083, 2012.
[7] R. Simutis, D. Dilijonas, L. Bastina, J. Friman, "Optimization of cash management for ATM network", *Information Technology and Control* 36(1A), 2007.
[8] G. Žylius, "Evaluation of ATM cash demand process factors applied for forecasting with CI models", *Copernican Journal of Finance & Accounting* 4(2):211–235, 2015.
[9] K. Bandara, C. Bergmeir, S. Smyl, "Forecasting across time series databases using recurrent neural networks on groups of similar series: a clustering approach", arXiv:1710.03222, 2017.
[10] V. Vangala, V. Ravi, "ATM cash demand forecasting in an Indian bank with chaos and deep learning", arXiv:2008.10365, 2020.
[11] T. Chen, C. Guestrin, "XGBoost: A scalable tree boosting system", *KDD*, 2016.
[12] L. Breiman, "Random forests", *Machine Learning* 45:5–32, 2001.
[13] S. Hochreiter, J. Schmidhuber, "Long short-term memory", *Neural Computation* 9(8), 1997.
[14] S. Bai, J. Z. Kolter, V. Koltun, "An empirical evaluation of generic convolutional and recurrent networks for sequence modeling", arXiv:1803.01271, 2018.
[15] F. X. Diebold, R. S. Mariano, "Comparing predictive accuracy", *Journal of Business & Economic Statistics* 13(3), 1995.
[16] S. Holm, "A simple sequentially rejective multiple test procedure", *Scandinavian Journal of Statistics* 6(2), 1979.
[17] V. Vovk, A. Gammerman, G. Shafer, *Algorithmic Learning in a Random World*. Springer, 2005 (conformal prediction).
[18] C. Bergmeir, J. M. Benítez, "On the use of cross-validation for time series predictor evaluation", *Information Sciences* 191:192–213, 2012.
[19] A. Munirova (người tổ chức), "Tinkoff ATM Competition: Predict ATM cash flow", cuộc thi cộng đồng trên Kaggle, hạn nộp bài 09/12/2018. https://www.kaggle.com/competitions/tinkoffatm. Tệp dùng: `kaggle_partners_2015_2016.csv`, 782 731 byte, ngày tạo tệp trên Kaggle 01/12/2019, SHA-256 bắt đầu bằng `53772579bc8c4d65`; tải về ngày 31/10/2026, trang mô tả dữ liệu truy cập ngày 09/12/2026; sử dụng theo quy định của cuộc thi.

## Phụ lục A — Nhật ký quyết định và các mối đe dọa đến tính hợp lệ

Phần này liệt kê, một cách minh bạch, những quyết định thiết kế đã được đưa ra **sau khi** nhìn thấy kết quả trên backtest hoặc holdout:

| Quyết định | Đưa ra khi nào | Ảnh hưởng |
|---|---|---|
| Giả thuyết dời lịch NN5 +1 ngày | Sau khi một reviewer phát hiện mẫu lễ lệch ngày. Bằng chứng mô tả lấy từ train; kiểm chứng bằng CV trên train/validation (notebook 03c) | Chỉ ảnh hưởng các đặc trưng lễ; không dùng dữ liệu test |
| Hiệu chỉnh conformal bằng origin hằng ngày | Sau khi thấy độ phủ dao động theo horizon trên backtest | Thay đổi phương pháp, không chỉnh tham số theo test |
| `budget_ratio` = 1.25 | Sau lần chạy thử trên holdout (ở mức 1.0 mọi chính sách đều bị bó ngân sách). Nhu cầu ở validation và backtest cũng ủng hộ mức này | Có thể làm lợi thế tương đối của P4 lạc quan hơn một chút |
| Dùng XGBoost cho P4 | Sau backtest | Backtest là tập test của mô hình dự báo, nhưng là tập "chọn" của phần ra quyết định. Holdout vẫn chưa được dùng |
| Loss L1 cho XGBoost | Sau reviewer (để so sánh công bằng với DL) | Áp dụng như nhau cho mọi lần chạy lại |
| Tinh chỉnh bằng kiểm định chéo 4 fold thay cho một tập xác thực | Sau reviewer (bám sát bài giảng Đánh giá mô hình) | Chỉ dùng tập huấn luyện và tập xác thực; tập kiểm tra vẫn chỉ dùng để báo cáo |
| Giữ $k = 4$ cho K-Means | Trước khi tính silhouette (silhouette tốt nhất ở $k = 3$) | Không đổi kết quả: WAPE CV 18.78 / 18.77 / 18.78% với $k=3$ / $k=4$ / không dùng cụm (notebook 06) |
| Residual dạng cộng, chuẩn hóa theo mức nền của ATM | Sau khi thấy residual tương đối "nổ" ở ngày nhu cầu thấp | Áp dụng cho mọi nguồn dự báo trong RQ3 |
| Phân vị lập kế hoạch $q = 0.9$ cho P4 | Đặt từ trước; phiên bản đầu chỉ kiểm tra bằng phép quét trên holdout. Sau phản biện, $q$ được kiểm tra lại trên giai đoạn kiểm tra (Bảng 6.2) và $q = 0.9$ vẫn tốt nhất | Holdout không còn dùng để chọn $q$ |
| Tinh chỉnh ROP ($z$, $c$) trên giai đoạn kiểm tra | Sau khi phản biện chỉ ra ROP dùng $z = 1.645$ chưa tinh chỉnh; khi đó nhóm đã thấy kết quả holdout của phiên bản đầu | Kết luận RQ2 đổi chiều ở S1, S3, S5. Bản mặc định được giữ lại (P2d, P3d) để đối chiếu |
| Kiểm tra tổng quát hóa (notebook 05) | Sau phản biện "chưa chứng minh được khả năng tổng quát hóa"; đã biết mọi kết quả NN5 | Không đổi kết quả nào trước đó; siêu tham số trên dữ liệu Nga được chọn bằng 28 ngày xác thực, không dùng 84 ngày kiểm tra |
| Kiểm tra bổ sung (notebook 06) | Sau phản biện lần hai; đã biết mọi kết quả | Không đổi số liệu đã báo cáo; chỉ thêm chẩn đoán (môi trường, $k$, hiệu chỉnh xác suất, chi phí tính toán, $q$ với 5 seed) |
| Góc nhìn "ngày gốc sạch" (từ 1998-02-01) | Đặt ra sau khi xem WAPE theo từng ngày gốc trên tập kiểm tra | Chỉ để mô tả, không dùng chọn mô hình; 5 ngày gốc, không kiểm định |

**Các mối đe dọa khác:**
- Chỉ có 12 ngày gốc theo tuần trong tập kiểm tra.
- Mùa Giáng sinh chỉ xuất hiện một lần trong tập huấn luyện.
- MILP bị giới hạn thời gian giải nên kết quả mô phỏng lệch khoảng ±1% giữa các lần chạy.
- Tham số ROP và phân vị $q$ của P4 được chọn trên giai đoạn kiểm tra (chứa mùa Giáng sinh). Trên chính giai đoạn này, P4 rẻ hơn ROP đã tinh chỉnh khoảng 8–11%, nhưng trên holdout thì đắt hơn ở S1, S3, S5.
- Trong phân tích độ nhạy, ROP được tinh chỉnh lại ở từng ô chi phí, còn $q$ của P4 giữ nguyên 0.9; so sánh này hơi có lợi cho ROP.
- Phần dư và dự báo backtest trên tập kiểm tra được dùng lại để dựng kịch bản sai số và để tinh chỉnh tham số chính sách; không ảnh hưởng số liệu độ chính xác dự báo.
- Chi phí vận hành là tham số mô phỏng.
- Dữ liệu là của Anh giai đoạn 1996–1998.
- Kiểm tra trên dữ liệu Nga (mục 5.9) chỉ có 49 ATM, 177 ngày huấn luyện và một giai đoạn kiểm tra không có ngày lễ, nên chưa nói được gì về mùa lễ ở một quốc gia khác. Đây là giao dịch tại điểm đối tác gần ATM chứ không phải lượng rút ATM, và phép biến đổi giá trị không được công bố [19].

## Phụ lục B — Tái lập kết quả

- **Thứ tự chạy trên Kaggle:**
  1. `01 → 02 → 03 → 03d`
  2. `03b` (GPU), `03c`, `04a`
  3. `04b`
  4. `05` chạy trên máy cá nhân, sau `03` (đọc `m3_xgb_tuning.csv`); cần thêm tệp `kaggle_partners_2015_2016.csv` [19].
  5. `06` chạy trên máy cá nhân, sau `03`, `03b`, `03d` và `04a`; đọc lại kết quả Kaggle và ghi các bảng `m6_*.csv`.

  Có thể dùng `python scripts/kaggle_push.py all`.
- **Seed:** 42. Có 43 unit test (`pytest tests`), kiểm tra rò rỉ dữ liệu, điền khuyết, ràng buộc phân bổ, bất biến mô phỏng, độ đo và kiểm định.
- **Bảng số liệu:** `reports/tables/`. Bảng tổng hợp: `docs/KetQua_Kaggle.md`, sinh bằng `scripts/make_results_md.py`.
