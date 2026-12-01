# Hộp đen công khai và Buồng kiểm chứng độc lập trong demo: cài, chạy trên máy, đưa lên web

Từ 28/11, theo ý thầy, hai trang đổi tên: **Phòng thi kín** thành **Buồng kiểm chứng độc lập** (đợt thi thật 19/11),
**Phòng thi: tự thi** thành **Hộp đen công khai**. Tên thư mục, tên tệp và lõi niêm phong giữ nguyên.

Module `phong_thi_kin` là một **module riêng** chạy **ngay trong demo**, ở trang
**Hộp đen công khai** (nhóm Kiểm chứng). Khi demo lên web, ai có link cũng tự làm được:

- nộp một tệp có nhãn để ra một bài thi cho mô hình HGB_B đã niêm phong;
- tự bốc một đề trong kho: module công bố mã cam kết trước, người bốc gõ chuỗi sau;
- xem sổ công khai, tải giấy chứng nhận, chạy script kiểm tra độc lập.

Kho thật của đợt thi 19/11 (8 đề còn niêm phong) **không** đưa lên web và không bị đụng tới.
Trên web dùng **kho đề diễn tập (web)** lấy từ test cuối đã chấm ngày 10/11, đúng như plan (đề diễn tập, không tính điểm).
Trang có ghi rõ điểm ở đây không phải kết quả mới.

---

## Phần A: cài và chạy trên máy (xong 23/11)

Mọi lệnh dưới đây gõ trong **terminal của VS Code đang có chữ `(venv_thu)` ở đầu dòng** (venv chạy demo).

1. Chép `cai_phong_thi_web.py` vào `D:\doan` rồi chạy:

       python D:\doan\cai_phong_thi_web.py

   Màn hình phải hiện **XONG**. Bước này chép module và trang mới vào `D:\doan\demo_giao_dien`, và thêm trang vào menu.
   Nó không đụng thư mục `phong_thi`. Nếu demo nằm ở thư mục khác thì thêm đường dẫn: `python D:\doan\cai_phong_thi_web.py <thư mục demo>`.

2. Chạy `D:\doan\demo_giao_dien\dung_phong_thi_web.bat` trong cùng terminal đó. Chờ chạy hết, khoảng 1 đến 3 phút. Lệnh này làm 5 bước:
   - khởi tạo phòng với mô hình `D:\doan\tach_file\model_HGB_B.joblib`, có kiểm mã 308e1bff…;
   - dựng kho 40 đề diễn tập từ `test_theo_file.parquet`;
   - đối chiếu với train (nếu có `train.parquet`);
   - niêm phong;
   - thử nhanh trên một bản nháp.

   **Chụp màn hình gửi em.** Ghi lại dòng **MÃ NIÊM PHONG**.

3. Chạy demo trong cùng terminal (có `(venv_thu)`):

       cd D:\doan\demo_giao_dien
       streamlit run app_dashboard.py

   Ở menu trái, ngay dưới **Buồng kiểm chứng độc lập**, mở **Hộp đen công khai**, rồi thử:
   - **Thi bằng dữ liệu của bạn:** bấm "Tải tệp mẫu", chọn đúng tệp đó, rồi bấm **Nộp và chấm**.
   - **Bốc đề trong kho:** bấm **Bước 1**, chụp mã cam kết, gõ một chuỗi bất kỳ, rồi bấm **Gửi chuỗi và bốc đề**.
   - **Kiểm tra sổ:** bấm **Chạy kiểm tra**. Kết quả đúng là 0 SAI.

   **Chụp màn hình từng thẻ gửi em.**

   Những lần thử này chỉ ghi vào sổ trên máy (thư mục `phong_thi_web\trang_thai`). Bản web sẽ mở một sổ mới, sạch.

4. (Tùy chọn) Muốn có cổng API `/exam/...` cho hệ thống khác gọi vào: trong thư mục demo chạy `python app_web.py`
   thay cho `chay_ung_dung.bat`. Mở `http://localhost:8501/exam/thong-tin` sẽ thấy thông tin phòng.

---

## Phần B: đưa demo lên web (Streamlit Community Cloud, miễn phí)

Thứ tự dưới đây đã sắp để không bước nào phải làm lại. Ba thứ **không bao giờ** dán vào khung chat, Zalo, email hay
thư mục demo: token GitHub, khóa `PHONG_THI_KHOA`, mật khẩu. Chúng chỉ dán vào ô Secrets của Streamlit.

| Sau khi xong | Ai xem được |
|---|---|
| Kho `xai-ids-demo` (mã demo, dữ liệu) | Chỉ chủ tài khoản (Private) |
| Kho `xai-ids-so-phong-thi` (sổ công khai) | Mọi người (Public): đó là bằng chứng |
| App `https://<tên>.streamlit.app` | Mọi người có link, sau bước B10 |

### B0. Chuẩn bị tài khoản và phần mềm

1. **GitHub:** đăng nhập github.com (chưa có thì Sign up, rồi xác nhận email).
2. **GitHub Desktop:** tải ở desktop.github.com, cài, mở, chọn **Sign in to GitHub.com**, cho phép trên trình duyệt.
3. **Streamlit Community Cloud:** vào share.streamlit.io, đăng nhập bằng GitHub, bấm **Authorize streamlit**.
   Cho phép kho riêng tư: bấm tên tài khoản (góc trái trên) → **Settings** → **Linked accounts** → mục Source control
   → **Connect here** → **Authorize streamlit**.

### B1. Tạo hai kho trên github.com (dấu + góc phải trên → New repository)

| Tên kho | Chế độ | Tích chọn |
|---|---|---|
| `xai-ids-so-phong-thi` | **Public** | tích **Add a README file** |
| `xai-ids-demo` | **Private** | **không** tích gì (kho trống: không README, không .gitignore, không license) |

### B2. Clone kho demo trống về máy

GitHub Desktop → **File** → **Clone repository** → thẻ **GitHub.com** → chọn `<tài khoản>/xai-ids-demo`
→ ô **Local path** sửa thành `D:\doan\demo_web` → **Clone**.
(Clone trước rồi mới gom vào, vì lệnh "create a repository" của GitHub Desktop có thể ghi đè `.gitattributes`.)

### B3. Gom demo vào thư mục đó

Trong terminal VS Code có `(venv_thu)`:

    cd D:\doan\demo_giao_dien
    python gom_demo_len_web.py

Màn hình phải có "Gom vào kho Git trống D:\doan\demo_web" và **XONG**. Script:
- chép 12 đề đã thi; **không** đọc, **không** chép 8 đề còn niêm phong và thư mục `bi_mat`;
- vá vài đường dẫn kiểu Windows để chạy được trên máy Linux của Streamlit;
- đặt giờ Việt Nam cho đồng hồ và nhật ký của demo khi chạy trên máy chủ (máy chủ dùng giờ UTC), và trả lại giờ sửa gốc
  của tệp dữ liệu (Git không giữ giờ sửa tệp), để "ghi lúc" và thứ tự các phiên gateway giống bản trên máy;
- thẻ "Máy chạy demo" ghi `Streamlit Cloud`; các câu nói số đo lấy ở đâu (thanh trái, trang Tổng quan SOC, trang Giám sát
  Gateway) nói rõ: phiên ghi sẵn đo trên máy cá nhân, phiên chạy trên web đo trên máy chủ web dùng chung;
- các câu "trên máy này" (người xem web hiểu là máy của họ) ghi rõ ở đâu: độ trễ trong bảng Hiệu năng mô hình đo trên máy
  nhóm; thẻ tài nguyên ở Điều tra cảnh báo đo trên máy chủ web; Kết quả cuối và Buồng kiểm chứng độc lập tính mã băm trên bản sao đã
  đưa lên; trang Buồng kiểm chứng độc lập chỉ sang trang Hộp đen công khai cho người muốn thi thử;
- không nhắc thầy, tên kênh nhắn tin (Zalo) hay "người ngoài nhóm": bỏ câu "Cỡ test… chưa có ý kiến khác của thầy" ở Kết
  quả cuối; trang Buồng kiểm chứng độc lập thay bằng bản web (thẻ Cách thi và giới hạn viết lại: quy trình, cơ chế bảo đảm, sai lệch,
  giới hạn; "mã lưu giữ độc lập" thay cho "mã người ngoài nhóm giữ"); ghi chú buổi thi 19/11, kết quả thử phá và câu giới
  hạn của script kiểm tra viết lại theo cùng cách. Sự việc giữ nguyên. Giấy chứng nhận và tệp khóa có mã băm nên giữ nguyên
  chữ gốc;
- không đưa lên các phiên "chạy từ ứng dụng" ghi trên máy nhóm (`gateway_*_live.*`), để trên web nhãn này chỉ là phiên chạy
  trên máy chủ web;
- xác suất của cảnh báo gateway ghi thống nhất 1 chữ số thập phân (vd 64.5%) ở mọi trang; chuông cảnh báo ghi 3 chữ số;
- bản web không ghi chữ "Nhóm 01" và ghi "Chuyên đề tốt nghiệp" thay cho "Chuyên đề tốt nghiệp" (demo trên máy giữ nguyên); không chép các thư mục sao lưu cũ `sao_luu_*`;
- viết `requirements.txt` lấy **đúng phiên bản** các gói đang cài trong venv_thu (cả streamlit, starlette, uvicorn);
- tạo `.gitattributes` để Git giữ nguyên từng byte (không đổi xuống dòng CRLF thành LF). Thiếu tệp này thì mã băm
  của các tệp ghi trên Windows (giấy chứng nhận, `tong_hop.csv` đợt 19/11...) trên web sẽ lệch với máy nhóm.

### B4. Thử bản gom trên máy

    cd D:\doan\demo_web
    streamlit run app_dashboard.py

- Điều tra cảnh báo: tải file lên, phân loại, giải thích chạy như bản gốc.
- Buồng kiểm chứng độc lập → Kiểm tra độc lập → **81 ĐẠT, 0 SAI, 8 LƯU Ý** (8 LƯU Ý là 8 đề còn niêm phong cố ý không đưa lên).
- Hộp đen công khai: mục Niêm phong là `9030eebf1f7f…`, không có dòng đỏ "KHÓA THI".

Nhấn Ctrl+C để tắt.

### B5. Đẩy lên GitHub

GitHub Desktop → thẻ **Changes** (khoảng 200 tệp) → ô Summary gõ `Ban dau: demo XAI-IDS va phong thi` → **Commit to main**
→ **Publish branch** (hoặc **Push origin**). Chờ tải lên xong.
Kiểm tra trên github.com: kho `xai-ids-demo` có nhãn **Private**, có tệp `.gitattributes`, `requirements.txt`, `app_dashboard.py`.

### B6. Tạo khóa máy chủ

Trong terminal có `(venv_thu)`, ở `D:\doan\demo_giao_dien`:

    python quan_tri_phong_thi.py tao-khoa

Chép dòng `PHONG_THI_KHOA = "..."` vào Notepad (không lưu tệp). Giữ nguyên khóa này suốt thời gian chạy web.

### B7. Gửi mã niêm phong cho người ngoài nhóm giữ

Gửi `9030eebf1f7f69ff1539b1572e8e25e0de8a1e37a2842151f355425c7e992fbc` (MÃ NIÊM PHONG in ra ở bước 4/5 của
`dung_phong_thi_web.bat`), giống cách giữ mã cam kết đợt 19/11. Giờ tin nhắn đó chứng minh mô hình và kho đã chốt trước
mọi lần thi trên web.

### B8. Tạo token cho kho sổ

github.com → ảnh đại diện → **Settings** → **Developer settings** → **Personal access tokens** → **Fine-grained tokens**
→ **Generate new token**:
- Token name: `so-phong-thi`; Expiration: **Custom**, chọn một ngày sau buổi bảo vệ;
- Repository access: **Only select repositories** → chọn `xai-ids-so-phong-thi`;
- Permissions → Repository permissions → **Contents** → **Read and write**. Không chọn quyền nào khác.

Bấm **Generate token**, chép token (bắt đầu bằng `github_pat_`) vào cùng Notepad. Token chỉ hiện một lần.

### B9. Tạo app trên share.streamlit.io

**Create app** → **Yup, I have an app**, rồi điền:
- Repository: `<tài khoản>/xai-ids-demo`. Branch: `main`. Main file path: `app_dashboard.py`.
- App URL: tự đặt, ví dụ `xai-ids-nhom01`.
- **Advanced settings**:
  - Python version: **3.14** (cùng máy nhóm). Bản Python không đổi được sau khi deploy.
  - Secrets: dán đủ 3 dòng, rồi **Save**:

        PHONG_THI_KHOA = "chuỗi ở bước B6"
        PHONG_THI_GITHUB_REPO = "<tài khoản>/xai-ids-so-phong-thi"
        PHONG_THI_GITHUB_TOKEN = "github_pat_... ở bước B8"

Bấm **Deploy**, chờ 5 đến 10 phút. Đóng Notepad, **không lưu**. Khi app chạy:
- đầu trang **Hộp đen công khai**: Niêm phong `9030eebf1f7f…`, Sổ 1 dòng, không có dòng đỏ;
- kho `xai-ids-so-phong-thi` trên github.com có thư mục `so/9030eebf1f7f/` gồm `nhat_ky.jsonl`, `niem_phong.json`,
  `phong.json`, `bang_ke.json`, `README.md`.

### B10. Mở cho mọi người xem

Trước khi mở (khuyên dùng): đặt **mã vào** cho hai việc ghi vào sổ công khai (nộp dữ liệu, bốc đề). Sổ chỉ ghi thêm,
không xóa được: không có mã thì người lạ có link cũng ghi được tên, ghi chú tùy ý vào sổ, và bốc hết các đề còn lại của
kho diễn tập (mỗi địa chỉ được 10 lượt bốc một giờ). Xem các trang, tải tệp và kiểm tra sổ thì không cần mã.
- Nghĩ một mã 6–12 ký tự, chỉ chữ và số, không dấu cách. Mã này gửi cho thầy và hội đồng kèm đường link (khác với khóa
  và token: hai thứ đó không gửi cho ai).
- Trong app: **Manage app** → **⋮** → **Settings** → **Secrets**, thêm một dòng rồi **Save**:

        PHONG_THI_MA_VAO = "mã của nhóm"

- **Manage app** → **⋮** → **Reboot app**. Trang **Hộp đen công khai** hiện ô "Mã vào (nhóm cấp kèm đường link)".
  Mã vào không nằm trong niêm phong, nên đặt, đổi hay bỏ mã không đổi mã niêm phong.

Kho demo là Private nên app mặc định chỉ chủ tài khoản xem được (mỗi tài khoản được 1 app riêng tư). Trong app, bấm
**Share** (góc phải trên) → **Make this app public**. Sau đó ai có link cũng mở được.

### B11. Thử bằng điện thoại (tắt Wi-Fi, dùng 4G)

1. Mở link → **Điều tra cảnh báo** chạy được.
2. **Hộp đen công khai** → nộp tệp mẫu → bốc một đề.
3. Mở `github.com/<tài khoản>/xai-ids-so-phong-thi/tree/main/so/9030eebf1f7f`: `nhat_ky.jsonl` có dòng mới.
4. Thẻ **Kiểm tra sổ** → **Chạy kiểm tra** → 0 SAI.

**Chụp màn hình gửi em**, rồi gửi link cho thầy.

---

## Lưu ý khi chạy trên web miễn phí

- App ngủ sau một thời gian không ai vào. Người vào đầu tiên chờ khoảng 1 phút; sổ tự lấy lại từ GitHub.
- Tệp người khác nộp mà không chọn "cho mọi người tải" sẽ mất khi app khởi động lại. Kết quả và mã băm vẫn còn trong sổ.
- Trang Buồng kiểm chứng độc lập trên web báo khoảng 8 LƯU Ý "không có tệp đề", vì 8 đề còn niêm phong cố ý không đưa lên. Không có SAI là đúng.
- Máy chủ web dùng chung cho mọi người xem:
  - trang Điều tra cảnh báo: quyết định và ghi chú của mỗi người chỉ lưu trong phiên của người đó (người khác không thấy,
    tải lại trang thì mất; bấm Tải nhật ký để giữ). Các quyết định nhóm lưu khi thử trên máy hiện là "nhật ký có sẵn";
  - mỗi lúc chỉ chạy được một gateway (trang Tổng quan SOC và Gateway trực tiếp). Người bấm sau được báo chờ vài phút.
    Lý do: các phiên không ghi đè nhật ký của nhau, và máy chủ miễn phí không hết bộ nhớ (mỗi gateway khoảng 0,5 GB).
- Muốn cập nhật web sau khi sửa demo: chạy lại `gom_demo_len_web.py` (xóa bản gom cũ, giữ nguyên `.git`), rồi trong
  GitHub Desktop bấm Commit → Push origin. App tự cập nhật.
- Không sửa thư mục `phong_thi_web` và các tệp lõi trong `phong_thi_kin` sau khi niêm phong; phòng sẽ tự khóa thi.
  Nếu bắt buộc phải đổi: `quan_tri_phong_thi.py niem-phong --mo-phong-moi --ly-do "..."`.

## Giới hạn cần nói khi bảo vệ

- Lượt bốc chỉ "kín" đối với chính người gõ chuỗi. Nhóm vận hành máy chủ nên biết số bí mật r; nếu nhóm tự giả làm người bốc
  thì chọn được đề. Vì vậy chỉ lượt do người ngoài nhóm tự bấm mới có giá trị chứng minh.
- Kho trên web là kho đề diễn tập từ test cuối, không tính điểm, nên không phải kết quả mới. Kết quả thi thật là đợt 19/11.
- Bài thi bằng dữ liệu nộp chỉ nói mô hình làm thế nào trên đúng dữ liệu đó. Nếu dữ liệu trùng train thì điểm cao giả;
  trang báo tỉ lệ dòng trùng train.
