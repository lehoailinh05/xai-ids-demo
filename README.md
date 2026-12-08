# XAI-IDS IoT: demo phát hiện xâm nhập có giải thích (CICIoT2023)

Chuyên đề tốt nghiệp, nhóm 01: Lê Thị Hoài Linh (A47490), Vũ Huy Hoàng (A47491), Trần Văn Huy (A47390).
Giảng viên hướng dẫn: PGS.TS Hoàng Trọng Minh.

Demo chạy chuỗi: dòng lưu lượng vào, phân loại, cảnh báo, giải thích bằng SHAP (phương pháp chính; LIME chỉ để đối chiếu), ghi nhật ký quyết định.
Mọi số đo lấy trên một máy tính cá nhân, giới hạn 1 luồng CPU. Không suy ra cho thiết bị biên hay yêu cầu thời gian thực.

## 1. Dữ liệu

- Nguồn: "CIC-IoT-Dataset2023 – Cleaned CICIoT2023 Parquet with duplicate observations retained" của Laurens D'hooge trên Kaggle (https://www.kaggle.com/datasets/dhoogla/ciciotdataset2023, Version 2, giấy phép CC BY-NC-SA 4.0), làm sạch từ bộ gốc CICIoT2023 của CIC/UNB (Neto và cộng sự, Sensors 2023). 46,776,697 dòng, 38 đặc trưng, 34 nhãn thuộc 8 nhóm. SHA-256 tệp parquet: 788b23fae99ab59cbe838add0dfc5d8b114fc6fad512855a7348ea1fbafaf1d0.
- **Thực nghiệm 1 (thăm dò; thư mục `processed`):** khử trùng trên 38 đặc trưng, lấy mẫu phân tầng 10%, chia 70/15/15 theo dòng (seed 42); train 1,436,309, validation 307,780, test 307,781 dòng. Test này đã được chấm hai lần (28/10 và 31/10) nên chỉ là số thăm dò; trên 18 đặc trưng mô hình dùng còn vector trùng giữa train và test. SHAP, LIME và gateway của demo dùng mô hình HGB_B của thực nghiệm này. Phân bố tập test là phân bố sau khi khử trùng lặp, không phải phân bố gốc của tập dữ liệu.
- **Thực nghiệm 2 (đánh giá cuối; thư mục `tach_file` và `test_moi`):** chia theo tệp nguồn. Train 990.156 dòng, validation 211.999 dòng, test 333.890 dòng từ 74 tệp, giữ lại trước khi huấn luyện, tối đa 50.000 dòng mỗi lớp. Cấu hình khóa lúc 22:09:39 ngày 08/11/2026 (`config_lock.json`); HGB_B được huấn luyện lại trên train mới (22,4 MB); test chấm đúng một lần lúc 14:32 ngày 10/11/2026. Trang "Kết quả cuối" của ứng dụng tính lại SHA-256 các tệp này và so với mã đã ghi.
- Test của thực nghiệm 2 gần cân bằng (không theo tỷ lệ tự nhiên) nên Macro-F1 không trọng số không so trực tiếp được với số của thực nghiệm 1. So cùng cơ sở thì dùng Macro-F1 có trọng số (quy về tỷ lệ lớp của dữ liệu sạch).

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

Tệp mẫu để thử trang Điều tra cảnh báo nằm trong `data_sample` (đổi bằng biến `XAIIDS_SAMPLES`; mặc định là thư mục `data_sample` cạnh ứng dụng). Trang Kết quả cuối đọc `XAIIDS_TEST` (mặc định `D:\doan\test_moi`) và `XAIIDS_LOCK` (mặc định `D:\doan\tach_file`), chỉ đọc, không ghi.

Từ 07/12/2026, năm trang Vận hành và An ninh AI có ô **Bộ số liệu** ở thanh bên. Mặc định là **Mô hình khóa**: HGB_B đã khóa (`XAIIDS_LOCK\model_HGB_B.joblib`, SHA-256 `308e1bff…`, được so lại trước khi nạp) và kết quả thực nghiệm bổ sung trong `XAIIDS_XAI` (mặc định `du_lieu\khoa_xai` cạnh ứng dụng; là bản chép của `D:\doan\khoa_xai`, bỏ thư mục model và tệp zip): `configs` (cấu hình, mã băm), `samples` (tệp mẫu rút từ tập kiểm định, nền LIME 20.000 dòng), `results` (SHAP, LIME, 18 phiên gateway GW01–GW06), `figures`, `logs`. Chọn **Sơ bộ** để xem lại số thăm dò trên test cũ chia theo dòng. Phiên gateway chạy từ ứng dụng trên mô hình khóa ghi vào `du_lieu\khoa_xai\live` (không đưa lên GitHub).

## 4. Chạy ứng dụng

    chay_ung_dung.bat

hoặc gõ tay:

    set XAIIDS_DIR=D:\doan\processed
    streamlit run app_dashboard.py

Các trang (giao diện nền tối kiểu trung tâm giám sát an ninh; mọi số đọc từ nhật ký và file kết quả thật):

| Nhóm | Trang | Nội dung |
|---|---|---|
| Vận hành | **Tổng quan SOC** (trang mặc định, cập nhật mỗi giây) | cập nhật mỗi giây ở hai chế độ (xem bên dưới): trạng thái IDS và mức đe dọa (tỷ lệ cảnh báo trong 50 dòng gần nhất), luồng xử lý có đường nối chuyển động, lưu lượng mỗi giây trong 60 giây gần nhất, thời gian phát hiện từng dòng, **luồng sự kiện** (từng dòng được phân loại và từng giải thích SHAP, kèm nhãn thật), **độ chính xác trên luồng** (đúng lớp, FAR, tỷ lệ phát hiện theo từng dòng đã phát), trạng thái ML-IDS, phân bố nhãn, **thử nhanh một luồng** |
| Vận hành | Giám sát Gateway | số đo chi tiết từng phiên, cảnh báo và giải thích, so sánh các phiên |
| Vận hành | Gateway trực tiếp | chạy gateway ngay trong ứng dụng |
| An ninh AI | Điều tra cảnh báo | nạp file, hàng đợi cảnh báo theo độ tin cậy, SHAP (chính) và LIME (đối chiếu), ghi quyết định |
| An ninh AI | Hiệu năng mô hình | so sánh mô hình trên test cũ (thăm dò), theo lớp, ma trận nhầm lẫn, MLP, SHAP toàn cục (kèm thử bỏ đặc trưng), mất cân bằng lớp (kèm đường cong học BruteForce/Web), **điểm vận hành** (precision cảnh báo theo tỷ lệ tấn công, ngưỡng FAR chọn trên validation và đánh giá trên tập xác nhận 2, đường ROC, mức sự cố, thời gian leo thang) |
| Kiểm chứng | **Kết quả cuối** | kết quả chấm đúng một lần của test tách theo tệp: số theo lớp, ma trận nhầm lẫn, từng tệp nguồn, HGB_B và cw_sqrt; tính lại SHA-256 các tệp khóa; nhật ký dùng tập test; giới hạn |

Thanh trên cùng (tự cập nhật mỗi giây) hiển thị dữ liệu đang dùng (thăm dò), chế độ gateway (trực tiếp, phát lại hay phiên đã ghi), mức đe dọa, mô hình chính, giờ và số cảnh báo có xác suất dưới 0,6. Thanh bên có thẻ "Máy chạy demo" với CPU, RAM của ứng dụng, giờ hiện tại và PID của gateway khi đang chạy.

Mã các trang nằm trong `demo/trang/`, khai báo bằng `st.navigation` trong `app_dashboard.py`. Thư mục không đặt tên `pages/`, vì tên đó làm Streamlit tự bật điều hướng kiểu cũ khi mở thẳng một trang con ngay sau khi khởi động server.

Hai chế độ cập nhật liên tục của trang Tổng quan SOC, đều dùng dữ liệu thật. Gateway phát lại vector đặc trưng đã trích sẵn của tập test (chưa có khâu bắt gói và trích đặc trưng); độ trễ là thời gian suy luận đo trên PC, một luồng CPU:

- **Trực tiếp** (nút "Chạy gateway thật", tham số tốc độ 5/10/20 dòng/s và 500 đến 5.000 dòng): khởi động `gateway_cli.py` như trang Gateway trực tiếp. Mô hình phân loại từng dòng của tập test ngay lúc đó, SHAP giải thích cảnh báo, trang đọc nhật ký đang ghi. Khi gateway xong, trang tự chuyển sang xem toàn bộ phiên vừa chạy. Tệp kết quả có đuôi `_live`, không ghi đè phiên đo cho báo cáo.
- **Phát lại** (mặc định khi mở trang): chiếu lại một phiên đã ghi đúng nhịp thời gian lúc ghi. Dòng i hiện ở giây i/tốc độ, giải thích của cảnh báo i hiện ở giây i/tốc độ cộng độ trễ giải thích đã ghi. Có thể tua ×2/×5/×10, phát lại từ đầu hoặc tới cuối. Không thêm hay sửa sự kiện nào. Cuối phiên mọi số trùng nhật ký và tóm tắt phiên; với phiên 10 dòng/s là 1.000 dòng, 947 cảnh báo, 947/947 giải thích, FAR trên luồng 14,89%, tỷ lệ phát hiện 98,64% (luồng lấy từ test cũ chia theo dòng, nên không phải số đánh giá cuối).

Nhãn thật trong luồng sự kiện và độ chính xác trên luồng được lấy lại từ `test.parquet` theo đúng cách gateway chọn dòng (seed 42, giống `kiem_tra_doc_lap.py` mục H). Chúng chỉ tính được vì luồng phát lại lấy từ tập test có nhãn.

## 5. Chạy gateway bằng dòng lệnh (dùng cho số liệu trong báo cáo)

    chay_gateway.bat 10 1000

hoặc `python gateway_cli.py TỐC_ĐỘ SỐ_DÒNG [ĐỘ_TRỄ_GIẢ_LẬP_MS]`. Gateway phát lại ngẫu nhiên các dòng của tập test (seed 42), phân loại từng dòng, đưa cảnh báo vào hàng đợi tối đa 50 phần tử, một luồng riêng tính SHAP. Kết quả ghi vào `gateway_log_rate{N}.jsonl` và `gateway_summary_rate{N}.json`, gồm thời gian phát hiện p50/p95/p99, độ trễ giải thích, RAM đỉnh và các bộ đếm queued/explained/dropped.

Trang Gateway trực tiếp chạy cùng chương trình này như một tiến trình riêng, tệp kết quả có đuôi `_live`. Vì dùng chung CPU với giao diện nên độ trễ cao hơn khi chạy bằng dòng lệnh; số liệu báo cáo lấy từ phiên chạy bằng dòng lệnh.

## 6. Kết quả chính

### Thực nghiệm 2: test tách theo tệp (đánh giá cuối)

Test: 333.890 dòng từ 74 tệp nguồn, giữ lại trước khi huấn luyện, tối đa 50.000 dòng mỗi lớp (mức này do nhóm đề xuất). Cấu hình đã khóa trước khi chấm; script chấm chạy đúng một lần và từ chối chạy lại. Mô hình chính HGB_B được giữ theo quy tắc đã khóa. cw_sqrt (trọng số lớp căn bậc hai) là ứng viên cho lớp Web, được chấm cùng một lần và báo cáo cùng nhau. Số liệu đọc từ `test_moi/test_results_theo_file.json`; trang "Kết quả cuối" hiển thị lại và tính lại SHA-256 các tệp.

| Chỉ số | HGB_B (chính) | cw_sqrt |
|---|---|---|
| Macro-F1 | 0.6089 (95%: 0.6071 đến 0.6108) | 0.6605 |
| Macro-F1 có trọng số | 0.6323 (95%: 0.6304 đến 0.6342) | 0.6456 |
| FAR (%) | 38.30 (95%: 37.87 đến 38.72) | 38.59 |
| Phát hiện tấn công (%) | 93.64 | 93.81 |
| DoS thành DDoS (%) | 69.92 | 49.06 |
| DDoS thành DoS (%) | 9.04 | 17.48 |

Theo lớp (dấu * là lớp tách theo dòng, không chứng tỏ khái quát sang tệp mới):

| Lớp | Dòng | Tệp | Precision | Recall | F1 | Recall cw_sqrt | F1 cw_sqrt |
|---|---|---|---|---|---|---|---|
| Benign | 50.000 | 1 | 0.6309 | 0.6170 | 0.6239 | 0.6141 | 0.6248 |
| BruteForce* | 11.740 | 1 | 0.9838 | 0.2426 | 0.3892 | 0.3147 | 0.4622 |
| DDoS | 50.000 | 35 | 0.5632 | 0.9093 | 0.6956 | 0.8248 | 0.7109 |
| DoS | 50.000 | 8 | 0.7645 | 0.2978 | 0.4286 | 0.5049 | 0.6007 |
| Mirai | 50.000 | 15 | 0.9994 | 0.9903 | 0.9948 | 0.9903 | 0.9948 |
| Recon* | 50.000 | 5 | 0.5173 | 0.8367 | 0.6393 | 0.8286 | 0.6481 |
| Spoofing* | 50.000 | 3 | 0.8877 | 0.8615 | 0.8744 | 0.8631 | 0.8834 |
| Web* | 22.150 | 6 | 0.9564 | 0.1277 | 0.2253 | 0.2299 | 0.3595 |

Lưu ý khi so với thực nghiệm 1: test này gần cân bằng nên Macro-F1 không trọng số (0.6089) không so trực tiếp được với 0.7026; số cùng cơ sở là Macro-F1 có trọng số (0.6323). Recall từng lớp và FAR không phụ thuộc thành phần test: Benign giảm từ 0.889 xuống 0.6170, DoS từ 0.530 xuống 0.2978, DDoS từ 0.956 xuống 0.9093. FAR 38.30% đo trên một tệp Benign duy nhất nên chưa đại diện cho nhiều môi trường.

### Thực nghiệm 1: test chia theo dòng (thăm dò, đã chấm hai lần)

| Mô hình | Macro-F1 | FAR (%) | Phát hiện (%) | Dung lượng (MB) | Trễ 1 dòng p50 (ms) |
|---|---|---|---|---|---|
| DecisionTree | 0.6192 | 24.61 | 99.03 | 3.2 | 1.1 |
| RandomForest | 0.6980 | 13.52 | 98.98 | 1,821.5 | 11.4 |
| HGB_B (chính) | 0.7026 | 10.89 | 98.91 | 32.5 | 22.4 |
| HGB_C | 0.6718 | 11.59 | 98.79 | 2.6 | 4.3 |

FAR là tỷ lệ Benign bị báo là tấn công. Thực nghiệm 1: recall BruteForce 22,6%, recall Web 13,3%, DoS→DDoS 46,6% (HGB_B).

### Thực nghiệm bổ sung (07/12/2026): XAI và gateway trên HGB_B đã khóa

Mã nguồn trong `scripts_thuc_nghiem/05_xai_mo_hinh_khoa`, kết quả trong `du_lieu/khoa_xai`; trang Hiệu năng mô hình và Giám sát Gateway (bộ Mô hình khóa) hiển thị đủ.

- SHAP: cộng tính đạt trên 300 dòng × 8 lớp (sai số lớn nhất 9,6e-14); năm đặc trưng đứng đầu: mean_packet_size, inter_arrival_time, ack_flag_number, header_length, max_packet_size.
- SHAP và LIME (240 cảnh báo, Bảng 5.5): Jaccard@5 0,359, top-1 trùng 44,6%, ổn định LIME 0,715, R² LIME trung bình 0,221; SHAP p50 67,0 ms, LIME p50 398,4 ms (1 luồng CPU).
- Gateway (6 kịch bản × 3 lần, Bảng 6.6): ở 5 và 10 dòng/s đạt đúng tốc độ đặt, giải thích 100% cảnh báo; đặt 20 và 50 dòng/s chỉ đạt khoảng 19,1 dòng/s vì SHAP và phát hiện dùng chung một tiến trình; thử tải +300 ms chỉ giải thích được 20,8% cảnh báo nhưng vẫn phát hiện đủ 1.000/1.000 dòng; tắt XAI giảm RAM đỉnh từ khoảng 296 xuống 203 MiB.

## 7. Giới hạn

- Bốn lớp BruteForce, Recon, Spoofing và Web tách theo dòng (cùng tệp với tập huấn luyện) nên số đo của chúng không chứng tỏ khái quát sang tệp mới.
- FAR chỉ đo trên một tệp Benign; BruteForce cũng chỉ có một tệp; Recon và Spoofing có hơn một nửa số dòng test từ một tệp.
- Mô hình và cấu hình được phát triển khi nhóm đã thấy tập kiểm định và hai lần chấm test cũ. Đánh giá cuối chạy trên dữ liệu chưa từng dùng nhưng không hoàn toàn độc lập với quá trình phát triển.
- Từ 07/12/2026, phần giải thích SHAP, LIME và gateway của demo mặc định dùng HGB_B đã khóa (990.156 dòng huấn luyện, 22,4 MB, cùng tệp đã chấm ở thực nghiệm 2). Bộ số liệu Sơ bộ vẫn giữ HGB_B của thực nghiệm 1 (chia theo dòng, 32,5 MB) để đối chiếu. Mẫu dùng cho SHAP, LIME và gateway của mô hình khóa lấy từ tập kiểm định (dùng chung tệp nguồn với tập huấn luyện), nên tỷ lệ đúng và FAR trên các mẫu đó lạc quan hơn đánh giá cuối.
- Cỡ test (tối đa 50.000 dòng mỗi lớp) do nhóm đề xuất.
- Bản CSV của CICIoT2023 không có dấu thời gian, IP hay mã thiết bị nên không chia theo thời gian hay thiết bị được; thực nghiệm 2 chia theo tệp nguồn.
- SHAP và LIME mô tả cách mô hình dùng đặc trưng, không phải nguyên nhân thật của cuộc tấn công. Độ trùng top 5 giữa hai phương pháp thấp, không cho biết phương pháp nào đúng.
- Lớp có ít dòng (ví dụ BruteForce, Web) cho số đo rất bất định.
- Mức tin cậy (Cần xem xét, Khá chắc, Rất chắc) là quy tắc theo ngưỡng xác suất, chỉ có giá trị tham khảo.
- Chưa kiểm chứng trên thiết bị biên hay trong điều kiện thời gian thực.

## Phòng thi kín (thực nghiệm bổ sung, 19/11/2026)

- Trang **Phòng thi kín** (nhóm Kiểm chứng) đọc kết quả buổi thi thật trong `D:\doan\phong_thi` (đặt biến môi trường `XAIIDS_PHONG_THI` nếu để chỗ khác): kết quả 12 lần thi, so với diễn tập, trình tự cam kết và số NIST, nút chạy script kiểm tra độc lập, và nút thử sửa nhật ký trên bản sao.
- Trang chỉ đọc, không ghi gì vào kho thi. Lệnh thi vẫn chạy bằng dòng lệnh (`python D:\doan\phong_thi\phong_thi.py thi --kho that`); trang không có nút thi.
- Ghi chú của nhóm (lần không tính, giờ gửi Zalo, mã đã gửi thầy) nằm ở `D:\doan\phong_thi\ghi_chu_thi_that.json`, ngoài kho thi.
- Kết quả chính thức của chuyên đề vẫn là test cuối ngày 10/11 (trang Kết quả cuối).
