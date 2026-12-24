# Lead Scoring cho tư vấn tuyển sinh

## Quyết định mà model hỗ trợ

Một tư vấn viên có nhiều hồ sơ đang mở nhưng thời gian liên hệ có hạn. Trong CRM, lọc nhóm lead cần chăm sóc, mở danh sách và sắp cột **Điểm hồ sơ** để ưu tiên các hồ sơ có điểm mới trong trang đang xem. Điểm thể hiện mức tương đồng với hồ sơ đã chuyển đổi trong bộ dữ liệu giáo dục tham chiếu. Lịch hẹn, yêu cầu ngừng liên hệ, trạng thái đã đăng ký và phản hồi thực tế vẫn do quy tắc CRM xử lý. Điểm thấp không phải căn cứ để loại khách hoặc từ chối dịch vụ.

## Dữ liệu, nhãn và phương pháp

Nguồn là file Lead Scoring.csv có sẵn trong dataset/archive. Dùng nhãn Converted của nguồn và kiểm tra mỗi Prospect ID xuất hiện đúng một lần. ID chỉ dùng kiểm tra trùng. Không sử dụng bộ lead_scoring_v2_dataset.csv với nhãn sinh từ quy tắc.

Hai tín hiệu là nhóm nguồn tiếp cận và nhóm nghề nghiệp có thể ghi nhận lúc tạo hồ sơ. Các mã SmartEdu và tên trong dữ liệu được chuẩn hóa trong lead_intake.py. Google Ads và Google được ánh xạ vào nhóm tìm kiếm rộng; cách gán nguồn giữa các hệ thống có thể khác nhau. Website chung, Zalo, TikTok và nghề nghiệp chưa ánh xạ không được tự suy diễn. Bỏ qua các trường có thể xuất hiện muộn như Tags, Lead Quality và Last Activity. Bộ nguồn thiếu mốc thời gian để xác minh thời điểm ghi nhận từng trường, tác động của cuộc gọi hay kết quả trong vòng 30 ngày.

Mô hình hồi quy logistic có điều chuẩn, dùng các biến phân loại one-hot. Huấn luyện ba cấu hình trên các hàng train có đủ trường tương ứng: cả hai tín hiệu, chỉ nguồn, chỉ nghề nghiệp. Mỗi hồ sơ dùng đúng một cấu hình. Khi cả hai đều thiếu, API trả 422 với mã insufficient_profile; backend giữ lịch sử, FE hiển thị “Chưa đủ dữ liệu hồ sơ”. Lỗi dịch vụ dùng trạng thái unavailable riêng. Giải thích lấy từ hệ số thực của model, được quy về mức trung bình theo tần suất của từng nhóm trong dữ liệu huấn luyện.

## Đánh giá xếp hạng

Chia phân tầng theo nhãn với seed 42, 7.392 lead train và 1.848 lead holdout. Hệ số triển khai là đúng hệ số đã đánh giá. Không tinh chỉnh theo holdout. 1.663 lead holdout có điểm, 185 lead không đủ tín hiệu. So sánh trên cùng 1.663 lead. Baseline chỉ dùng tỷ lệ chuyển đổi theo nguồn trên train với 20 quan sát giả ở mức trung bình toàn train; nguồn chưa biết dùng trung bình train.

| Phương pháp | Precision trong top 20% | Lift | Average precision | ROC-AUC | Brier |
|---|---:|---:|---:|---:|---:|
| Chọn ngẫu nhiên, kỳ vọng | 41,61% | 1,00 | 0,416 | 0,500 | 0,244 |
| Chỉ dùng nguồn | 54,12% | 1,30 | 0,502 | 0,600 | 0,231 |
| Lead Intake v4 | 69,99% | 1,68 | 0,618 | 0,682 | 0,215 |

Top 20% tương đương 333 lead. Với những lead bằng điểm tại ngưỡng, tính kỳ vọng khi chọn ngẫu nhiên trong nhóm đồng điểm. Mức chênh so với baseline theo nguồn là 15,87 điểm phần trăm, khoảng percentile 95% từ 1.000 lần bootstrap ghép cặp trên holdout là 12,83–18,91 điểm phần trăm. Khoảng này chỉ mô tả bất định lấy mẫu ở nguồn hiện tại.

Kết quả không ước lượng mức tăng đăng ký do gọi điện. Chỉ có 39 lead thuộc nhóm sinh viên trong holdout, trong khi có 1.098 lead thuộc nhóm chưa có việc làm. Cơ cấu khách và ý nghĩa kênh tuyển sinh ở từng trung tâm có thể rất khác. Chưa có đánh giá ngoài thời gian, theo trung tâm hoặc kiểm chứng hiệu chuẩn tại SmartEdu. Cần theo dõi độ phủ của từng nhóm và dành lượt tư vấn cho hồ sơ không có điểm.

## Tích hợp và tái lập

Hai endpoint POST /predict-lead-v2 và /explain-lead-v2 dùng cùng artifact lead_intake_v4.json. Giữ contract lead_scoring_3 với model_version lead_intake_lr_4, score_type public_dataset_model_score và prediction_horizon_days null. Các trường số probability và conversion_probability phục vụ tương thích giao thức. Cột điểm hiển thị theo thang 100. Tương tác thay đổi scoring_stage và gợi ý chăm sóc; cùng hồ sơ thì điểm intake giữ nguyên.

Tại thư mục SmartEdu_CRM_AI, chạy bằng môi trường đã ghim:

```powershell
& 'D:\DA\DACN\smartedu-ai-env\python.exe' train_lead_intake.py
& 'D:\DA\DACN\smartedu-ai-env\python.exe' -m unittest test_lead_intake test_dropout_integration
```

Artifact JSON chứa hệ số, hash dữ liệu, phiên bản sklearn, kết quả kiểm định và phân bố nhóm. Inference của model mới đọc hệ số JSON trực tiếp. Endpoint lead v1 cũ vẫn có artifact pickle riêng.

Để xác nhận giá trị tại trung tâm, dùng snapshot được phép sử dụng, chờ đủ 30 ngày cho cả nhãn dương và âm, tách theo thời gian và tránh để cùng lead xuất hiện ở hai phía. So sánh Precision@K theo số lượt tư vấn thực có, độ phủ và tỷ lệ lead bị bỏ sót ở từng nhóm. Chỉ cân nhắc công bố xác suất đăng ký của trung tâm sau bước này.
