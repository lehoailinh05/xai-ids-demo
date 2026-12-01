# Mã nguồn thực nghiệm — XAI-IDS IoT

Thư mục này tổng hợp mã nguồn thực nghiệm cốt lõi của đề tài **Ứng dụng trí tuệ nhân tạo có thể giải thích (XAI) trong hệ thống phát hiện xâm nhập cho mạng IoT** trên bộ dữ liệu CICIoT2023 (không bao gồm dữ liệu thô, môi trường ảo hay 8 đề niêm phong chưa mở):

- `01_tien_xu_ly_va_huan_luyen/`: Làm sạch, lấy mẫu 10%, chia phân tầng 70/15/15, chọn 18 đặc trưng, huấn luyện Decision Tree / Random Forest / HGB_B / HGB_C / MLP, thử nghiệm mất cân bằng lớp và kiểm tra rò rỉ dữ liệu.
- `02_giai_thich_shap_lime/`: Tính SHAP toàn cục/cục bộ (TreeExplainer), đối chiếu LIME (Jaccard@5), đo thời gian và kiểm chứng tính cộng tính của SHAP.
- `03_danh_gia_tach_theo_file/`: Tách dữ liệu theo tệp nguồn, huấn luyện lại HGB_B, khóa cấu hình SHA-256 (`config_lock.json`) và chấm điểm đúng một lần ngày 10/11/2026.
- `04_buong_kiem_chung_nist/`: Mã nguồn Buồng kiểm chứng độc lập gắn chuỗi ngẫu nhiên công khai NIST Randomness Beacon và kiểm tra chống sửa nhật ký.

**Demo trực tuyến (8 trang):** https://xai-ids.streamlit.app/
