# XAI-IDS IoT: demo phát hiện xâm nhập có giải thích (CICIoT2023)

Đồ án tốt nghiệp, nhóm 01: Lê Thị Hoài Linh (A47490), Vũ Huy Hoàng (A47491), Trần Văn Huy (A47390).
Giảng viên hướng dẫn: PGS.TS Hoàng Trọng Minh.

Demo chạy chuỗi: dòng lưu lượng vào, phân loại, cảnh báo, giải thích bằng SHAP (phương pháp chính; LIME chỉ để đối chiếu), ghi nhật ký quyết định.
Mọi số đo lấy trên một máy tính cá nhân, giới hạn 1 luồng CPU. Không suy ra cho thiết bị biên hay yêu cầu thời gian thực.

## 1. Dữ liệu

- Nguồn: "CIC-IoT-Dataset2023 – Cleaned CICIoT2023 Parquet with duplicate observations retained" của Laurens D'hooge trên Kaggle (https://www.kaggle.com/datasets/dhoogla/ciciotdataset2023, Version 2, giấy phép CC BY-NC-SA 4.0), làm sạch từ bộ gốc CICIoT2023 của CIC/UNB (Neto và cộng sự, Sensors 2023). 46,776,697 dòng, 38 đặc trưng, 34 nhãn thuộc 8 nhóm. SHA-256 tệp parquet: 788b23fae99ab59cbe838add0dfc5d8b114fc6fad512855a7348ea1fbafaf1d0.
- **Bản v2 (dùng cho số liệu báo cáo):** khử trùng theo đúng 18 đặc trưng mô hình dùng; chia theo nhóm = vector đặc trưng (một vector chỉ nằm ở một tập); lấy mẫu 10% số vector mỗi lớp; chia 70/15/15 phân tầng (seed 42); vector mâu thuẫn nhãn chỉ bị loại ở train. Thử trọng số lớp, SMOTE (chỉ trên train) và Focal Loss cho lớp ít mẫu; mọi lựa chọn làm trên validation; test mở một lần. Chi tiết và bảng điểm kiểm: `processed_v2/BAO_CAO_TIEU_CHI_I.md`, `processed_v2/BAO_CAO_GOP_Y_GVHD.md` (sinh bởi `code_pipeline_v2`).
- Bản v1 (thư mục `processed`, giữ để đối chiếu): khử trùng trên 38 đặc trưng, lấy mẫu phân tầng 10%, chia 70/15/15 (seed 42); train 1,436,309, validation 307,780, test 307,781 dòng. Bản này còn vector trùng giữa train và test trên 18 đặc trưng mô hình dùng.
- Phân bố tập test là phân bố sau khi khử trùng lặp, không phải phân bố gốc của tập dữ liệu.

## 2. Cài đặt

Cần Python 3.14 (nhóm dùng 3.14.8). Mở cmd trong thư mục này:

    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt

## 3. Thư mục dữ liệu và mô hình

Ứng dụng đọc từ biến môi trường `XAIIDS_DIR` (mặc định `D:\doan\processed`). Thư mục này cần có:

| Tệp | Nội dung |
|---|---|
| model_&lt;tên&gt;.joblib | mô hình chính; tên lấy từ mục `main_model` của test_results.json (v1: HGB_B) |
| selected_features.json | 18 đặc trưng |
| test.parquet | tập test |
| test_results.json | kết quả các mô hình trên test |
| mlp_val_results.json | đối chứng MLP trên validation |
| shap_hgb_results.json, shap_global_hgb.png | SHAP toàn cục |
| lime_jaccard_results.json | đối chiếu SHAP và LIME ngoại tuyến |
| gateway_log_*.jsonl, gateway_summary_*.json | nhật ký và tóm tắt các phiên gateway |
| app_analysis_log.jsonl | nhật ký quyết định (ứng dụng tự tạo) |

Tệp mẫu để thử trang Điều tra cảnh báo nằm trong `data_sample` (đổi bằng biến `XAIIDS_SAMPLES`).

## 4. Chạy ứng dụng

    chay_ung_dung.bat

hoặc gõ tay:

    set XAIIDS_DIR=D:\doan\processed
    streamlit run app_dashboard.py

Dữ liệu v2 (số liệu báo cáo): ở thư mục `demo_tuan_9` chạy `chay_ung_dung_v2.bat` (đọc `processed_v2_goi`).

Các trang (giao diện nền tối kiểu trung tâm giám sát an ninh; mọi số đọc từ nhật ký và file kết quả thật):

| Nhóm | Trang | Nội dung |
|---|---|---|
| Vận hành | **Tổng quan SOC** (trang mặc định, cập nhật mỗi giây) | cập nhật mỗi giây ở hai chế độ (xem bên dưới): trạng thái IDS và mức đe dọa (tỷ lệ cảnh báo trong 50 dòng gần nhất), luồng xử lý có đường nối chuyển động, lưu lượng mỗi giây trong 60 giây gần nhất, thời gian phát hiện từng dòng, **luồng sự kiện** (từng dòng được phân loại và từng giải thích SHAP, kèm nhãn thật), **độ chính xác trên luồng** (đúng lớp, FAR, tỷ lệ phát hiện theo từng dòng đã phát), trạng thái ML-IDS, phân bố nhãn, **thử nhanh một luồng** |
| Vận hành | Giám sát Gateway | số đo chi tiết từng phiên, cảnh báo và giải thích, so sánh các phiên |
| Vận hành | Gateway trực tiếp | chạy gateway ngay trong ứng dụng |
| An ninh AI | Điều tra cảnh báo | nạp file, hàng đợi cảnh báo theo độ tin cậy, SHAP (chính) và LIME (đối chiếu), ghi quyết định |
| An ninh AI | Hiệu năng mô hình | so sánh mô hình trên test v2, theo lớp, ma trận nhầm lẫn, MLP, SHAP toàn cục (kèm thử bỏ đặc trưng), mất cân bằng lớp (kèm đường cong học BruteForce/Web), **điểm vận hành** (precision cảnh báo theo tỷ lệ tấn công, ngưỡng FAR chọn trên validation và đánh giá trên tập xác nhận 2, đường ROC, mức sự cố, thời gian leo thang) |
| Kiểm chứng | **Kiểm chứng số liệu** | kết quả kiểm tra độc lập (tính lại từng con số), bảng điểm kiểm tiêu chí (i), góp ý giảng viên và **đánh giá bổ sung** (kèm so sánh giao thức với bài báo gốc), dữ liệu, dòng thời gian quyết định, xem và tải báo cáo |

Thanh trên cùng (tự cập nhật mỗi giây) hiển thị dữ liệu đang dùng (v1/v2), chế độ gateway (trực tiếp, phát lại hay phiên đã ghi), mức đe dọa, mô hình chính, giờ và số cảnh báo có xác suất dưới 0,6. Thanh bên có thẻ "Máy chạy demo" với CPU, RAM của ứng dụng, giờ hiện tại và PID của gateway khi đang chạy.

Mã các trang nằm trong `demo/trang/`, khai báo bằng `st.navigation` trong `app_dashboard.py`. Thư mục không đặt tên `pages/`, vì tên đó làm Streamlit tự bật điều hướng kiểu cũ khi mở thẳng một trang con ngay sau khi khởi động server.

Hai chế độ cập nhật liên tục của trang Tổng quan SOC, đều dùng dữ liệu thật. Gateway phát lại vector đặc trưng đã trích sẵn của tập test (chưa có khâu bắt gói và trích đặc trưng); độ trễ là thời gian suy luận đo trên PC, một luồng CPU:

- **Trực tiếp** (nút "Chạy gateway thật", tham số tốc độ 5/10/20 dòng/s và 500 đến 5.000 dòng): khởi động `gateway_cli.py` như trang Gateway trực tiếp. Mô hình phân loại từng dòng của tập test ngay lúc đó, SHAP giải thích cảnh báo, trang đọc nhật ký đang ghi. Khi gateway xong, trang tự chuyển sang xem toàn bộ phiên vừa chạy. Tệp kết quả có đuôi `_live`, không ghi đè phiên đo cho báo cáo.
- **Phát lại** (mặc định khi mở trang): chiếu lại một phiên đã ghi đúng nhịp thời gian lúc ghi. Dòng i hiện ở giây i/tốc độ, giải thích của cảnh báo i hiện ở giây i/tốc độ cộng độ trễ giải thích đã ghi. Có thể tua ×2/×5/×10, phát lại từ đầu hoặc tới cuối. Không thêm hay sửa sự kiện nào. Cuối phiên mọi số trùng nhật ký và tóm tắt phiên; với phiên 10 dòng/s là 1.000 dòng, 925 cảnh báo, 925/925 giải thích, FAR trên luồng 11,84%, tỷ lệ phát hiện 99,13%.

Nhãn thật trong luồng sự kiện và độ chính xác trên luồng được lấy lại từ `test.parquet` theo đúng cách gateway chọn dòng (seed 42, giống `kiem_tra_doc_lap.py` mục H). Chúng chỉ tính được vì luồng phát lại lấy từ tập test có nhãn.

## 5. Chạy gateway bằng dòng lệnh (dùng cho số liệu trong báo cáo)

    chay_gateway.bat 10 1000

hoặc `python gateway_cli.py TỐC_ĐỘ SỐ_DÒNG [ĐỘ_TRỄ_GIẢ_LẬP_MS]`. Gateway phát lại ngẫu nhiên các dòng của tập test (seed 42), phân loại từng dòng, đưa cảnh báo vào hàng đợi tối đa 50 phần tử, một luồng riêng tính SHAP. Kết quả ghi vào `gateway_log_rate{N}.jsonl` và `gateway_summary_rate{N}.json`, gồm thời gian phát hiện p50/p95/p99, độ trễ giải thích, RAM đỉnh và các bộ đếm queued/explained/dropped.

Trang Gateway trực tiếp chạy cùng chương trình này như một tiến trình riêng, tệp kết quả có đuôi `_live`. Vì dùng chung CPU với giao diện nên độ trễ cao hơn khi chạy bằng dòng lệnh; số liệu báo cáo lấy từ phiên chạy bằng dòng lệnh.

## 6. Kết quả chính trên tập test

### Bản v2 (số liệu báo cáo)

Test v2: 223.858 dòng, mở một lần. Mô hình chính chọn trên validation theo quy tắc nhẹ nhất trong phạm vi 0,005 Macro-F1 so với ứng viên tốt nhất. Số liệu đọc từ `processed_v2/test_results.json`.

| Mô hình | Kỹ thuật mất cân bằng | Macro-F1 | FAR (%) | Phát hiện (%) | Recall BruteForce (%) | Recall Web (%) | DoS→DDoS (%) | Dung lượng (MB) | Trễ 1 dòng p50 (ms) |
|---|---|---|---|---|---|---|---|---|---|
| HGB_B_sqrtw (chính) | trọng số lớp căn bậc hai của balanced | 0.7015 | 13.83 | 98.65 | 28.6 | 18.5 | 29.2 | 12.4 | 8.8 |
| DecisionTree | trọng số lớp balanced (có từ bản v1) | 0.6129 | 25.13 | 98.54 | 30.1 | 29.2 | 15.8 | 2.9 | 0.5 |
| RandomForest | trọng số lớp balanced_subsample (có từ bản v1) | 0.6924 | 13.71 | 98.53 | 22.4 | 12.0 | 28.8 | 1,698.7 | 4.5 |
| HGB_A | không xử lý mất cân bằng | 0.6741 | 12.00 | 98.41 | 20.9 | 13.9 | 48.2 | 5.4 | 4.3 |
| HGB_B | không xử lý mất cân bằng | 0.6948 | 11.39 | 98.49 | 21.9 | 11.7 | 44.8 | 33.0 | 23.0 |
| HGB_C | không xử lý mất cân bằng | 0.6714 | 12.05 | 98.31 | 23.0 | 10.6 | 50.0 | 3.3 | 4.9 |
| HGB_D | không xử lý mất cân bằng | 0.6881 | 11.37 | 98.43 | 21.4 | 12.8 | 46.5 | 19.5 | 13.7 |
| HGB_E | không xử lý mất cân bằng | 0.6784 | 12.05 | 98.34 | 21.9 | 9.8 | 49.2 | 3.7 | 3.0 |
| HGB_B_cw | trọng số lớp balanced | 0.6465 | 20.06 | 98.90 | 48.5 | 48.0 | 15.1 | 5.5 | 4.2 |
| HGB_B_smote | SMOTE trên train (lớp dưới 20.000 dòng bổ sung tới 20.000) | 0.6921 | 11.68 | 98.48 | 26.5 | 16.9 | 44.9 | 33.0 | 22.5 |

Tập xác nhận độc lập (223.867 dòng lấy từ các vector chưa từng dùng, mở một lần sau ba kiểm tra theo nhận xét lần 2 và mốc khóa cấu hình): HGB_B_sqrtw đạt Macro-F1 0.7050, FAR 13.99%, recall BruteForce 29.2%, recall Web 22.6%, DoS→DDoS 29.2% (`processed_v2/xac_nhan_results.json`).

Test v2 chỉ có 196 dòng BruteForce và 367 dòng Web nên recall của hai lớp này rất bất định (khoảng tin cậy 95% trong `BAO_CAO_GOP_Y_GVHD.md`). MLP chỉ được đánh giá trên validation (Macro-F1 0.6513 so với 0.7006 của HGB_B_sqrtw); Focal Loss trên MLP xem tab "Mất cân bằng lớp" của trang Kết quả mô hình.

### Bản v1 (chỉ để đối chiếu, test v1 đã mở hai lần)

| Mô hình | Macro-F1 | FAR (%) | Phát hiện (%) | Dung lượng (MB) | Trễ 1 dòng p50 (ms) |
|---|---|---|---|---|---|
| DecisionTree | 0.6192 | 24.61 | 99.03 | 3.2 | 1.1 |
| RandomForest | 0.6980 | 13.52 | 98.98 | 1,821.5 | 11.4 |
| HGB_B (chính) | 0.7026 | 10.89 | 98.91 | 32.5 | 22.4 |
| HGB_C | 0.6718 | 11.59 | 98.79 | 2.6 | 4.3 |

FAR là tỷ lệ Benign bị báo là tấn công. Bản v1: recall BruteForce 22,6%, recall Web 13,3%, DoS→DDoS 46,6% (HGB_B).

## 7. Giới hạn

- Mô hình chính được chọn trên validation. Ở bản v1, tập test đã được mở hai lần (một lần chạy sơ bộ, một lần chính thức). Bản v2 dùng tập test mới, mở đúng một lần, có khóa an toàn và nhật ký quyết định.
- Bản CSV của CICIoT2023 không có dấu thời gian, IP hay mã thiết bị nên không chia theo thời gian/thiết bị được; bản v2 chia theo nhóm vector đặc trưng và kiểm tra thêm chia theo nhóm file, gần trùng (xem `BAO_CAO_GOP_Y_GVHD.md`).
- SHAP và LIME mô tả cách mô hình dùng đặc trưng, không phải nguyên nhân thật của cuộc tấn công. Độ trùng top 5 giữa hai phương pháp thấp, không cho biết phương pháp nào đúng.
- Lớp có ít dòng (ví dụ BruteForce, Web) cho số đo rất bất định.
- Mức tin cậy (Cần xem xét, Khá chắc, Rất chắc) là quy tắc theo ngưỡng xác suất, chỉ có giá trị tham khảo.
- Chưa kiểm chứng trên thiết bị biên hay trong điều kiện thời gian thực.
