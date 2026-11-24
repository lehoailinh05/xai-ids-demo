# -*- coding: utf-8 -*-
"""phong_thi_kin: module PHÒNG THI KÍN độc lập cho mô hình phân loại (bản web).

Ai nạp dữ liệu có nhãn lên là ra một bài thi cho mô hình đã niêm phong; hoặc tự bốc một đề trong kho
bằng cơ chế cam kết - mở (module công bố mã cam kết trước, người bốc gõ chuỗi sau). Mọi bước ghi vào một
sổ móc xích công khai; ai cũng kiểm tra lại được bằng trình duyệt hoặc bằng kiem_tra_phong_thi_web.py.

Chỗ kết nối: mô hình cắm vào qua lớp chuyển đổi trong mo_hinh.py; dữ liệu theo một lược đồ cột cố định
ghi trong phong.json; hệ thống khác gọi vào qua API HTTP trong web.py.
"""
PHIEN_BAN = "phong_thi_kin_web/1"
