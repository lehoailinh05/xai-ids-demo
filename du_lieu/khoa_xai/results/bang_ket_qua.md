# Kết quả thực nghiệm bổ sung trên HGB_B đã khóa (308e1bff…)

Tổng hợp lúc 2026-12-08T16:46:35+07:00. Mẫu lấy từ tập kiểm định của bản khóa (cùng tệp nguồn với tập huấn luyện), không mở tập kiểm thử cuối. Số chính thức giữ nguyên: macro-F1 0,6089; DR 93,64%; FAR 38,30% (một tệp Benign).

## T2 – SHAP

- Cộng tính (300 mẫu × 8 lớp, logit): sai số trung bình 9.9e-15, p95 2.8e-14, lớn nhất 9.6e-14; 0 ca vượt 10⁻⁶.
- Toàn cục (3.565 mẫu): top 5 = mean_packet_size, inter_arrival_time, ack_flag_number, header_length, max_packet_size. Hạng 1 mean_packet_size: lớp đóng góp lớn nhất Mirai (54,2%), phần của Mirai 54,2%.
- kích thước gói trung bình (mean_packet_size): hạng 1 (sơ bộ: hạng 1)
- khoảng thời gian giữa hai gói (inter_arrival_time): hạng 2 (sơ bộ: hạng 2)
- Đối chiếu nhóm A (DDoS – DoS, n = 20): tổng Δ trung bình 0,830 logit; 100% mẫu nghiêng về lớp 1; đặc trưng chính: header_length (-1,24), fin_flag_number (-1,02), psh_flag_number (-0,71)
- Đối chiếu nhóm B (Recon – Benign, n = 20): tổng Δ trung bình 1,217 logit; 100% mẫu nghiêng về lớp 1; đặc trưng chính: header_length (0,94), ack_flag_number (0,80), https (-0,42)
- Đối chiếu nhóm C (DDoS – DoS, n = 10): tổng Δ trung bình -7,275 logit; 0% mẫu nghiêng về lớp 1; đặc trưng chính: mean_packet_size (-3,91), header_length (-1,36), min_packet_size (-1,24)
- Đối chiếu nhóm D (Recon – Benign, n = 10): tổng Δ trung bình -2,451 logit; 0% mẫu nghiêng về lớp 1; đặc trưng chính: https (-1,62), header_length (0,76), inter_arrival_time (-0,72)

## Bảng 5.5 – SHAP và LIME

| Chỉ số | HGB_B sơ bộ | HGB_B đã khóa |
|---|---|---|
| Số mẫu | 230 | 240 (đúng 160, sai 80) |
| Jaccard@5 | 0,401 | 0,359 |
| Top-1 Agreement | 44,8% | 44,6% |
| Jaccard – đúng | 0,408 | 0,344 |
| Jaccard – sai | 0,385 | 0,391 |
| Ổn định LIME | 0,647 | 0,715 |
| Trung thành LIME (R² TB) | Chưa báo cáo | 0,221 |
| SHAP p50 / p95 | 66,4 / 71,2 ms | 67,0 / 105,3 ms |
| LIME p50 / p95 | 152,9 / 176,1 ms | 398,4 / 532,7 ms |

Hai cột dùng mô hình và tập mẫu khác nhau, không suy ra cải thiện do huấn luyện lại. Mốc ngẫu nhiên Jaccard@5 = 0,174.

## Đồng thuận SHAP–LIME theo nhóm (mục 5.2)

Tính lại từ results/lime/shap_lime_comparison.csv (mỗi dòng một mẫu của bước 3), không chạy lại LIME.

| Nhóm | Số mẫu (đúng / sai) | Jaccard@5: tất cả / đúng / sai | Top-1 (%): tất cả / đúng / sai |
|---|---|---|---|
| Tất cả | 240 (160 / 80) | 0,359 / 0,344 / 0,391 | 44,6 / 43,1 / 47,5 |
| Benign | 30 (20 / 10) | 0,384 / 0,352 / 0,446 | 63,3 / 55,0 / 80,0 |
| BruteForce | 30 (20 / 10) | 0,380 / 0,371 / 0,399 | 70,0 / 80,0 / 50,0 |
| DDoS | 30 (20 / 10) | 0,413 / 0,399 / 0,440 | 20,0 / 30,0 / 0,0 |
| DoS | 30 (20 / 10) | 0,393 / 0,390 / 0,399 | 6,7 / 0,0 / 20,0 |
| Mirai | 30 (20 / 10) | 0,353 / 0,366 / 0,327 | 40,0 / 40,0 / 40,0 |
| Recon | 30 (20 / 10) | 0,416 / 0,452 / 0,343 | 56,7 / 45,0 / 80,0 |
| Spoofing | 30 (20 / 10) | 0,299 / 0,268 / 0,361 | 56,7 / 65,0 / 40,0 |
| Web | 30 (20 / 10) | 0,238 / 0,153 / 0,409 | 43,3 / 30,0 / 70,0 |

## Bảng 6.6 – Gateway (trung bình ± độ lệch chuẩn, 3 lần)

| Mã | Tốc độ thực (dòng/s) | Det. p50 (ms) | Det. p95 (ms) | XAI p95 đầu cuối (ms) | R_exp (%) | RAM đỉnh (MiB) |
|---|---|---|---|---|---|---|
| GW01 | 5,00 ± 0,00 | 21,38 ± 0,03 | 24,18 ± 0,25 | 49 ± 0 | 100,0 ± 0,0 | 296 ± 0 |
| GW02 | 10,01 ± 0,00 | 19,31 ± 0,63 | 23,01 ± 0,39 | 48 ± 0 | 100,0 ± 0,0 | 296 ± 0 |
| GW03 | 19,13 ± 0,12 | 53,70 ± 0,12 | 56,58 ± 0,31 | 44 ± 2 | 100,0 ± 0,0 | 296 ± 0 |
| GW04 | 19,07 ± 0,28 | 53,94 ± 0,65 | 56,71 ± 1,02 | 43 ± 2 | 100,0 ± 0,0 | 296 ± 0 |
| GW05 | 20,01 ± 0,00 | 18,78 ± 0,16 | 51,41 ± 10,98 | 17.797 ± 20 | 20,8 ± 0,0 | 296 ± 0 |
| GW06 | 20,01 ± 0,00 | 19,84 ± 0,29 | 22,83 ± 0,08 | N/A | N/A | 203 ± 0 |

| Mã | N_det | N_alert | N_exp | N_drop | N_error | Tồn đọng |
|---|---|---|---|---|---|---|
| GW01 | 1.000 ± 0 | 936 ± 0 | 936 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| GW02 | 1.000 ± 0 | 936 ± 0 | 936 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| GW03 | 1.000 ± 0 | 936 ± 0 | 936 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| GW04 | 1.000 ± 0 | 936 ± 0 | 936 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| GW05 | 1.000 ± 0 | 936 ± 0 | 195 ± 0 | 741 ± 0 | 0 ± 0 | 0 ± 0 |
| GW06 | 1.000 ± 0 | 936 ± 0 | N/A | N/A | N/A | N/A |

Cân bằng N_alert = N_exp + N_drop + N_error + tồn đọng ở mọi phiên bật XAI: đúng. Phân loại đủ 1.000 dòng ở mọi phiên: đúng. Đây là thử nghiệm phát lại dữ liệu, không phải bắt gói trực tiếp.
