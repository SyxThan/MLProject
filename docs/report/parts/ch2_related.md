### 2.11 Các nghiên cứu liên quan

| Công trình | Nội dung chính | Liên hệ với đề tài |
|---|---|---|
| Simutis và cộng sự (2007) [7] | Mạng neural dự báo nhu cầu theo ngày, sau đó tối ưu lượng nạp theo chi phí vốn, chi phí nạp và chi phí dịch vụ | Cùng khung "dự báo → tối ưu". Kết quả phụ thuộc tỷ lệ chi phí, vì vậy đề tài làm phân tích độ nhạy theo p/h và f |
| Žylius (2015) [8] | Phân tích các yếu tố của nhu cầu ATM: mùa vụ tuần, tháng, năm; ngày lễ; ngày lương | Cơ sở cho các nhóm đặc trưng lịch, ngày lương, lễ |
| Ben Taieb và cộng sự (2012) [6] | So sánh các chiến lược dự báo nhiều bước (Recursive, Direct, MIMO) trên chính bộ NN5 | Cơ sở để chọn chiến lược Direct |
| Bandara, Bergmeir, Smyl (2017) [9] | LSTM global trên NN5, có phân cụm chuỗi | Cơ sở cho LSTM global và cho đặc trưng cụm |
| Vangala & Ravi (2020) [10] | Dữ liệu ATM của một ngân hàng Ấn Độ: Random Forest cho sMAPE tốt nhất; LSTM và 1D-CNN không khác RF có ý nghĩa thống kê | Đề tài kiểm chứng lại câu hỏi "học sâu có hơn mô hình cây không" trên NN5, bằng cùng một khung kiểm tra và kiểm định |

**Khoảng trống đề tài nhắm tới.** Đa số công trình chỉ dừng ở độ chính xác dự báo, hoặc chỉ tối ưu với một dự báo cho trước. Rất ít công trình đo trực tiếp quan hệ **WAPE → tổng chi phí** dưới cùng một chính sách, khi ràng buộc ngân sách và thời gian giao được mô hình hóa tường minh. Đề tài đo quan hệ này trong thí nghiệm RQ3 (mục 6.4).
