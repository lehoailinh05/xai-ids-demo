# CDTN_Linh_HGBB_XAI_Final

Thực nghiệm bổ sung SHAP, LIME và gateway trên mô hình HGB_B đã khóa (SHA-256 `308e1bff5443d10c690ad1146c4cc0a8940e5db3021c53caf7aa82345908c837`, 407 vòng, 22,38 MiB), theo Hướng dẫn thực nghiệm bổ sung của PGS. TS Hoàng Trọng Minh. Số chính thức giữ nguyên: macro-F1 0,6089; DR 93,64%; FAR 38,30% (một tệp Benign).

## Lệnh chạy thực tế

Môi trường: `D:\doan\venv_thu` (Python 3.14.8, scikit-learn 1.9.1, numpy 2.5.4, pandas 3.1.0, shap 0.54.1, lime 0.2.0.1); mọi script tự đặt OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS = 1.

```powershell
D:\doan\venv_thu\Scripts\Activate.ps1
cd D:\doan\demo_web\scripts_thuc_nghiem\05_xai_mo_hinh_khoa
python 01_check_model.py    # T1
python 02_shap_evaluation.py    # T2
python 03_lime_comparison.py    # T3
python 04_gateway_evaluation.py    # T4
python 06_ve_lai_hinh_doi_chieu.py    # vẽ lại hình đối chiếu, 08/12
python 05_export_results.py    # T5
```

Đường dẫn trong gói là tương đối so với thư mục gói. Dữ liệu gốc: `tach_file/train.parquet`, `tach_file/val.parquet` (không đưa vào gói; mã băm trong manifest.json).

## Ý nghĩa thư mục

- `configs/`: experiment_config.json (toàn bộ cấu hình, hạt, số mẫu thực tế), model_sha256.txt, data_manifest.json.
- `samples/`: 6 tập mẫu cố định của T1 (XAI-Global, XAI-Local = xai_comparison_samples, XAI-Additivity, XAI-Stability, XAI-Contrastive, Gateway-Replay) và 20.000 dòng nền LIME.
- `scripts/`: 01–05 (T1–T5), 06_ve_lai_hinh_doi_chieu.py (vẽ lại hình đối chiếu từ CSV), _chung.py (phần dùng chung), gateway_cli_khoa.py (bản sao riêng của gateway_cli.py), README.md.
- `results/shap`, `results/lime`, `results/gateway` (mỗi phiên một thư mục GWxx_Rk), `final_summary.csv`, `bang_doi_chieu_so_bo_va_khoa.csv`, `bang_ket_qua.md`.
- `figures/`: hình T2, T3, T4. `logs/`: màn hình từng script, từng phiên và nhật ký mọi lần chạy (nhat_ky_chay.txt).
- `dashboard/`: 9 tệp: ảnh chụp các trang dashboard dùng mô hình khóa và GHI_CHU_DASHBOARD.md (nội dung cập nhật, cách chụp, sai khác so với kế hoạch).

## Điều kiện đo

- Một luồng tính toán: mọi script đặt OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS = 1 trước khi nạp numpy.
- Máy: 12th Gen Intel(R) Core(TM) i5-1240P, 12 nhân / 16 luồng logic, RAM 15,7 GiB, Windows-11-10.0.26300-SP0.
- Các bước chạy lần lượt, không chồng nhau (logs/nhat_ky_chay.txt): T1 xong 20:38 ngày 07/12/2026, T2 20:51 ngày 07/12/2026, T3 21:03 ngày 07/12/2026, T4 21:34 ngày 07/12/2026.
- Hướng dẫn chạy yêu cầu khi đo T3, T4: cắm sạc, máy không ngủ, tắt trình duyệt và ứng dụng nặng, không mở demo cùng lúc. Gói không ghi lại chế độ nguồn của máy. Độ ổn định giữa ba lượt đo T3 (p50 theo lượt): SHAP 72,9 / 64,4 / 65,5 ms; LIME 407,3 / 388,8 / 402,0 ms.

## Giới hạn và sai lệch so với kế hoạch

- Tập kiểm định của bản khóa dùng chung tệp nguồn với tập huấn luyện: tỷ lệ đúng, FAR trên mẫu và trên luồng gateway lạc quan hơn số đánh giá cuối, không phải số đánh giá.
- Hai cột sơ bộ / đã khóa khác mô hình và khác tập mẫu; không gọi chênh lệch là cải thiện.
- Gateway là phát lại dữ liệu trên máy cá nhân, không phải bắt gói trực tiếp.
- Số mẫu thực tế: XAI-Local 240, XAI-Global 3.565, XAI-Contrastive A 20, B 20, C 10, D 10. Không giảm số mẫu, số lượt so với kế hoạch; lớp thiếu mẫu (BruteForce, Web ở XAI-Global) lấy toàn bộ tập kiểm định của lớp đó.
- Rút mẫu làm luôn trong 01_check_model.py (kế hoạch đặt ở script 02_build_samples.py). Gateway chạy bằng bản sao gateway_cli_khoa.py để không đổi trang Gateway trực tiếp trong lúc đo.
- Dashboard: nền LIME 20.000 dòng (kế hoạch 5.000) để cùng cấu hình T3; dùng các tệp mẫu của thực nghiệm thay tệp mới sample_val_khoa_500_with_label.csv; ô Bộ số liệu cho 5 trang thay một thẻ SHAP; biến XAIIDS_XAI thay XAIIDS_XAI_DIR; không chạy gom_demo_len_web.py (công cụ này xóa sạch demo_web), sửa thẳng demo_web. Chi tiết trong dashboard/GHI_CHU_DASHBOARD.md.

## Lỗi còn tồn tại

1. Gateway bão hòa khi bật SHAP: GW03, GW04 đặt 20 và 50 dòng/s chỉ đạt 19,13 và 19,07 dòng/s; phát hiện p50 tăng lên 53,7–53,9 ms (GW02: 19,3 ms; GW06 tắt XAI ở 20 dòng/s: 19,8 ms). Bước phát hiện và SHAP chạy chung một tiến trình Python (khóa GIL). Hướng sửa: tách worker XAI sang tiến trình riêng.
2. Quá tải GW05 (trễ giả lập 300 ms mỗi lần giải thích): chỉ 20,8% cảnh báo được giải thích, 741 cảnh báo bị bỏ mỗi lần; phát hiện vẫn đủ 1.000/1.000 dòng.
3. Thời gian một lần SHAP trong gateway (p50 38,8–42,0 ms ở GW01–GW04) thấp hơn khi đo riêng ở T3 (p50 67,0 ms); chưa xác định nguyên nhân (giả thuyết: Windows xếp tiến trình lên nhân P hoặc nhân E khác nhau của CPU). Bảng 5.5 dùng số T3.
4. LIME đợt này đo một luồng tính toán nên chậm hơn số sơ bộ (đo nhiều luồng): không so thời gian giữa hai cột.
5. R² cục bộ của LIME thấp (trung bình 0,221; 30/240 mẫu dưới 0,1): LIME chỉ dùng để đối chiếu, không dùng để kết luận.
6. Heatmap figures/shap/fig_shap_by_class.png dùng thang màu tuyến tính: ô lớn nhất (Mirai × mean_packet_size) làm các ô khác nhạt; đọc theo số in trong ô (dashboard dùng thang căn bậc hai).
7. Dashboard: bảng nằm trong tab chưa mở đôi khi vẽ thiếu cho tới khi bấm vào tab (cách Streamlit vẽ bảng ẩn); gateway chạy trong trang chậm hơn chạy bằng dòng lệnh vì dùng chung CPU với giao diện; nhãn "MB" của RAM và dung lượng trên dashboard và trong nhật ký gateway cũ thực chất là MiB (2^20 byte).

## Cập nhật ngày 08/12/2026 (sau lần đóng gói đầu lúc 21:38 ngày 07/12)

- Vẽ lại figures/shap/fig_contrastive_dos_ddos.png, fig_contrastive_benign_recon.png bằng 06_ve_lai_hinh_doi_chieu.py từ results/shap/shap_contrastive.csv, không tính lại SHAP (bản 07/12: chú thích ô dưới che thanh syn_flag_number, time_to_live; màu hai nhóm trùng màu chiều ủng hộ). Mã băm ở results/shap/ve_lai_hinh_doi_chieu.json.
- Thêm Top-1 cho mẫu đúng / sai và bảng đồng thuận theo nhóm (toàn bộ, đúng, sai, từng lớp; mục 5.2), tính lại từ results/lime/shap_lime_comparison.csv, không chạy lại bước 3.
- final_summary.csv ghi N/A cho các chỉ số XAI của GW06 (XAI tắt, mẫu số bằng 0).
- Bảng đối chiếu ghi RAM sơ bộ bằng MiB: tệp sơ bộ ghi nhãn MB nhưng tính bằng 2^20 byte.
- Thêm thư mục dashboard/ (ảnh chụp dashboard, GHI_CHU_DASHBOARD.md) và các mục Điều kiện đo, Lỗi còn tồn tại trong README.
