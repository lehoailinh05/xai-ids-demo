# 05_xai_mo_hinh_khoa – Thực nghiệm bổ sung SHAP, LIME, gateway trên HGB_B đã khóa

Theo "Hướng dẫn thực nghiệm bổ sung" của PGS. TS Hoàng Trọng Minh và `KE_HOACH_THUC_NGHIEM_BO_SUNG.md`.
Mô hình duy nhất: HGB_B đã khóa, SHA-256 `308e1bff5443d10c690ad1146c4cc0a8940e5db3021c53caf7aa82345908c837`
(22,38 MiB, 407 vòng). Mã thực nghiệm bản 07/12/2026.

## Trước khi chạy

1. Đã chạy bản sửa lần 12 (`python D:\doan\sua_web_lan12.py`) và đẩy lên GitHub.
2. Cắm sạc. Trong lúc chạy bước 3 và 4, đặt máy không tự ngủ: Settings → System → Power & battery (Windows 10: Power & sleep) → mục Sleep khi cắm sạc chọn Never.
3. Khi chạy bước 3 và 4 (có đo thời gian): tắt trình duyệt, Zalo, ứng dụng nặng; không mở demo (streamlit) cùng lúc.

## Mở cửa sổ lệnh (mỗi lần mở cửa sổ mới đều gõ lại)

```powershell
D:\doan\venv_thu\Scripts\Activate.ps1
cd D:\doan\demo_web\scripts_thuc_nghiem\05_xai_mo_hinh_khoa
python --version
```

Đúng khi: dòng cuối là `Python 3.14.8`, đầu dòng lệnh có `(venv_thu)`.
Nếu lệnh Activate báo chữ đỏ: không sao, trong các lệnh dưới thay chữ `python` bằng `D:\doan\venv_thu\Scripts\python.exe`.
Mọi script tự đặt OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS = 1 (mục 3.2), không cần gõ.

## Các bước

| Bước | Lệnh | Thời gian | Đúng khi |
|---|---|---|---|
| 1 (T1) | `python 01_check_model.py` | 1–2 phút | mọi dòng kiểm có ĐẠT, 7 tệp mẫu "đã ghi", chữ XONG BƯỚC 1 |
| 2 (T2) | `python 02_shap_evaluation.py` | khoảng 5 phút | "Số ca vượt 1e-6 … 0 ĐẠT", chữ XONG BƯỚC 2 |
| 3 (T3) | `python 03_lime_comparison.py` | 5–10 phút | in BẢNG 5.5, chữ XONG BƯỚC 3 |
| 4 (T4) | `python 04_gateway_evaluation.py` | khoảng 30 phút | 18 dòng "cân bằng ĐÚNG" (GW06: N/A), BẢNG 6.6, XONG BƯỚC 4 |
| 5 (T5) | `python 05_export_results.py` | vài giây | T1–T4 "đủ ĐẠT", có `D:\doan\khoa_xai\CDTN_Linh_HGBB_XAI_Final.zip` |

Sau mỗi bước, chụp phần cuối màn hình (từ bảng kết quả đến chữ XONG) gửi em.
Bước 4 bị ngắt (mất điện, lỡ đóng cửa sổ): gõ lại đúng lệnh đó; phiên đã xong được giữ, chỉ chạy phiên còn thiếu.

## Khi thấy DỪNG hoặc LỖI

Không sửa tệp, không chạy lại nhiều lần. Chụp màn hình từ chữ DỪNG/LỖI gửi em. Nhật ký đầy đủ ở `D:\doan\khoa_xai\logs`.

- "sai môi trường": chưa kích hoạt venv_thu (dòng `Python:` ở đầu phải là `...venv_thu\Scripts\python.exe`).
- "đã chạy xong trước đó": bước đó đã có kết quả, không cần chạy lại. Chỉ thêm `--chay-lai` khi em dặn.
- "không khớp hồ sơ niêm phong": tệp mô hình hoặc dữ liệu khác bản khóa. Dừng, báo em (theo mục 3.4: báo thầy).

## Không làm

- Không mở tập kiểm thử cuối `test_theo_file.parquet` (mã tự chặn mọi đường dẫn chứa test_theo_file, test_moi, phong_thi).
- Không chạy `gom_demo_len_web.py`; không chạy `gateway_cli.py` cũ cho thực nghiệm này (nó ghi đè nhật ký sơ bộ).
- Không cài, không nâng cấp gói. Không sửa tệp trong `D:\doan\khoa_xai\samples` (mã kiểm mã băm, sửa là dừng).

## Kết quả

`D:\doan\khoa_xai\`: `configs\`, `samples\`, `results\shap|lime|gateway\`, `figures\shap|lime|gateway\`, `logs\`,
`results\final_summary.csv`, `results\bang_doi_chieu_so_bo_va_khoa.csv`, `results\bang_ket_qua.md` (bảng 5.5, 6.6 viết sẵn
số kiểu Việt Nam), `manifest.json`, `README.md`, `CDTN_Linh_HGBB_XAI_Final.zip` (gói gửi thầy, mục 8).

## Đối chiếu với hướng dẫn của thầy

| Hướng dẫn | Trong mã |
|---|---|
| 3.3 kiểm mô hình, SHA-256 đủ 64 ký tự, 18/8, 407 vòng, seed 42 | `01_check_model.py` mục 1–3 |
| 3.4 sáu tập mẫu, hạt 42, không lấy lặp | `01_check_model.py` mục 6 (mỗi tập, mỗi lớp một dòng ngẫu nhiên con của hạt 42) |
| 5.1 nền LIME 20.000 dòng train | `01_check_model.py` (`lime_background_20k.parquet`) |
| 4.1 cộng tính 300 × 8, ngưỡng 10⁻⁶, logit | `02_shap_evaluation.py` mục 1 (vượt ngưỡng thì dừng) |
| 4.2 I_jc, I_j, heatmap 8 × 18, nhóm tương quan | `02_shap_evaluation.py` mục 2–3 (cùng cách tổng hợp với báo cáo cũ) |
| 4.3 nhóm A–D, Δφ, ln(p1/p2) | `02_shap_evaluation.py` mục 5 |
| 5.2–5.4 Jaccard@5, Top-1, ổn định hạt 1–3, exp.score, thời gian 10 khởi động + 3 lượt | `03_lime_comparison.py` |
| 6.2 không ghi đè mô hình, nhật ký cũ; hàng đợi 50 | `gateway_cli_khoa.py` (bản sao riêng của gateway_cli.py) |
| 6.4 EXPLAIN_ENABLED = False / EXPLAIN_EXTRA_DELAY_MS = 300 | `GW_NO_XAI=1` (GW06) / tham số thứ ba 300 (GW05), do `04_gateway_evaluation.py` đặt |
| 6.5–6.8 N_in … N_error, tồn đọng, R_det, R_exp, R_drop, Q, cân bằng, 18 phiên | `gateway_cli_khoa.py`, `04_gateway_evaluation.py` |
| 7–8 tổng hợp, đóng gói, manifest, README | `05_export_results.py` |

Mẫu lấy từ tập kiểm định của bản khóa, dùng chung tệp nguồn với tập huấn luyện: tỷ lệ đúng, FAR trên mẫu và trên luồng
gateway lạc quan hơn số đánh giá cuối, không phải số đánh giá. Số chính thức giữ nguyên: macro-F1 0,6089; DR 93,64%;
FAR 38,30% (một tệp Benign).

## Cập nhật 08/12/2026 (hoàn tất gói T5)

Thêm `06_ve_lai_hinh_doi_chieu.py` (vẽ lại hai hình đối chiếu hai lớp từ `results\shap\shap_contrastive.csv`, không nạp
mô hình, không tính lại SHAP) và `05_export_results.py` bản 2 (Top-1 cho mẫu đúng / sai và bảng đồng thuận theo nhóm,
N/A cho GW06, RAM sơ bộ ghi MiB, README của gói thêm Điều kiện đo, Lỗi còn tồn tại; kiểm thư mục dashboard).

| Bước | Lệnh | Thời gian | Đúng khi |
|---|---|---|---|
| vẽ lại hình | `python 06_ve_lai_hinh_doi_chieu.py` | vài giây | 3 dòng kiểm có ĐẠT, chữ XONG VẼ LẠI |
| 5 (T5, bản 2) | `python 05_export_results.py` | vài giây | T1–T4 "đủ ĐẠT"; dòng dashboard, hình đối chiếu, đồng thuận đều ĐẠT; có gói zip |

Hai lệnh này chỉ ghi trong `D:\doan\khoa_xai`, không đổi mẫu, kết quả T1–T4 hay mô hình.
