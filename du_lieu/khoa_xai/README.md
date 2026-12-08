# CDTN_Linh_HGBB_XAI_Final

Thực nghiệm bổ sung SHAP, LIME và gateway trên mô hình HGB_B đã khóa (SHA-256 `308e1bff5443d10c690ad1146c4cc0a8940e5db3021c53caf7aa82345908c837`, 407 vòng, 22,38 MiB), theo Hướng dẫn thực nghiệm bổ sung của PGS. TS Hoàng Trọng Minh.

## Lệnh chạy thực tế

Môi trường: `D:\doan\venv_thu` (Python 3.14.8, scikit-learn 1.9.1, numpy 2.5.4, pandas 3.1.0, shap 0.54.1, lime 0.2.0.1); mọi script tự đặt OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS = 1.

```powershell
D:\doan\venv_thu\Scripts\Activate.ps1
cd D:\doan\demo_web\scripts_thuc_nghiem\05_xai_mo_hinh_khoa
python 01_check_model.py    # T1
python 02_shap_evaluation.py    # T2
python 03_lime_comparison.py    # T3
python 04_gateway_evaluation.py    # T4
python 05_export_results.py    # T5
```

Đường dẫn trong gói là tương đối so với thư mục gói. Dữ liệu gốc: `tach_file/train.parquet`, `tach_file/val.parquet` (không đưa vào gói; mã băm trong manifest.json).

## Ý nghĩa thư mục

- `configs/`: experiment_config.json (toàn bộ cấu hình, hạt, số mẫu thực tế), model_sha256.txt, data_manifest.json.
- `samples/`: 6 tập mẫu cố định của T1 (XAI-Global, XAI-Local = xai_comparison_samples, XAI-Additivity, XAI-Stability, XAI-Contrastive, Gateway-Replay) và 20.000 dòng nền LIME.
- `scripts/`: 5 script, _chung.py (phần dùng chung) và gateway_cli_khoa.py (bản sao riêng của gateway_cli.py).
- `results/shap`, `results/lime`, `results/gateway` (mỗi phiên một thư mục GWxx_Rk), `final_summary.csv`, `bang_doi_chieu_so_bo_va_khoa.csv`, `bang_ket_qua.md`.
- `figures/`: hình T2, T3, T4. `logs/`: màn hình từng script, từng phiên và nhật ký mọi lần chạy (nhat_ky_chay.txt).
- `dashboard/`: ảnh và ghi chú cập nhật dashboard.

## Giới hạn và sai lệch so với kế hoạch

- Tập kiểm định của bản khóa dùng chung tệp nguồn với tập huấn luyện: tỷ lệ đúng, FAR trên mẫu và trên luồng gateway lạc quan hơn số đánh giá cuối, không phải số đánh giá.
- Hai cột sơ bộ / đã khóa khác mô hình và khác tập mẫu; không gọi chênh lệch là cải thiện.
- Gateway là phát lại dữ liệu trên máy cá nhân, không phải bắt gói trực tiếp.
- Số mẫu thực tế: XAI-Local 240, XAI-Global 3565, XAI-Contrastive {'A': 20, 'B': 20, 'C': 10, 'D': 10}.
