# -*- coding: utf-8 -*-
"""BẢN SAO SỔ TRÊN GITHUB (tùy chọn). Dùng khi đặt phòng thi trên máy chủ miễn phí có ổ đĩa tạm (Render...):
mỗi khi sổ có dòng mới, module đẩy sổ lên một kho GitHub công khai; khởi động lại thì tải sổ về.
Lợi thêm: GitHub ghi giờ của từng lần đẩy, nên mã cam kết được neo ở một nơi nhóm không sửa được giờ, và ai cũng
xem được lịch sử sổ, kể cả khi máy chủ phòng thi tắt. Chỉ dùng thư viện chuẩn (urllib).

Biến môi trường: PHONG_THI_GITHUB_REPO="tai_khoan/ten_kho", PHONG_THI_GITHUB_TOKEN="github_pat_..." (token chỉ có
quyền Contents: Read and write trên đúng kho đó), tùy chọn PHONG_THI_GITHUB_NHANH (mặc định main),
PHONG_THI_GITHUB_THU_MUC (mặc định so), PHONG_THI_GITHUB_API (để thử với máy giả).
"""
import base64
import hashlib
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from .chung import bay_gio, sha_bytes


class LoiGuong(Exception):
    pass


class GuongGitHub:
    def __init__(self, repo, token, nhanh="main", thu_muc="so", api="https://api.github.com", timeout=12):
        self.repo, self.token, self.nhanh = repo.strip().strip("/"), token.strip(), nhanh
        self.thu_muc = thu_muc.strip("/")
        self.api, self.timeout = api.rstrip("/"), timeout
        self._sha = {}
        self.khoa = threading.Lock()

    def url_xem(self, ten=""):
        p = "/".join(x for x in (self.thu_muc, ten) if x)
        return f"https://github.com/{self.repo}/tree/{self.nhanh}/{p}"

    def _duong(self, ten):
        return f"{self.thu_muc}/{ten}" if self.thu_muc else ten

    def _goi(self, method, path, body=None, accept="application/vnd.github+json"):
        url = f"{self.api}/repos/{self.repo}/contents/{urllib.parse.quote(path)}"
        if method == "GET":
            url += "?ref=" + urllib.parse.quote(self.nhanh)
        data = json.dumps(body).encode("utf-8") if body is not None else None
        h = {"Authorization": f"Bearer {self.token}", "Accept": accept, "User-Agent": "phong-thi-kin-web",
             "X-GitHub-Api-Version": "2022-11-28"}
        if data is not None:
            h["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, method=method, headers=h)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()
        except (urllib.error.URLError, OSError) as e:
            raise LoiGuong(f"không kết nối được GitHub ({type(e).__name__})")

    def tai(self, ten):
        """Tải nội dung một tệp (bytes); không có tệp thì None."""
        st, b = self._goi("GET", self._duong(ten), accept="application/vnd.github.raw")
        if st == 404:
            return None
        self._bao_quyen(st)
        if st != 200:
            raise LoiGuong(f"GitHub trả mã {st} khi tải {ten}")
        return b

    @staticmethod
    def _bao_quyen(st):
        if st in (401, 403):
            raise LoiGuong(f"GitHub từ chối (mã {st}): token sai, hết hạn hoặc thiếu quyền Contents trên kho sổ")

    def _lay_sha(self, path):
        st, b = self._goi("GET", path, accept="application/vnd.github.object")
        if st == 404:
            return None
        self._bao_quyen(st)
        if st != 200:
            raise LoiGuong(f"GitHub trả mã {st} khi đọc {path}")
        return json.loads(b)["sha"]

    @staticmethod
    def sha_blob(data):
        """Mã blob kiểu git (GitHub trả mã này) để bỏ qua khi tệp trên GitHub đã đúng nội dung."""
        return hashlib.sha1(b"blob " + str(len(data)).encode("ascii") + b"\0" + data).hexdigest()

    def day(self, ten, data, thong_diep):
        path = self._duong(ten)
        with self.khoa:
            for lan in range(2):
                sha = self._sha.get(path)
                if sha is None and lan == 0:
                    sha = self._lay_sha(path)
                    if sha is not None:
                        self._sha[path] = sha
                if sha == self.sha_blob(data):
                    return
                body = {"message": thong_diep, "content": base64.b64encode(data).decode("ascii"), "branch": self.nhanh}
                if sha:
                    body["sha"] = sha
                st, b = self._goi("PUT", path, body)
                if st in (200, 201):
                    self._sha[path] = json.loads(b)["content"]["sha"]
                    return
                if st in (409, 422) and lan == 0:
                    self._sha[path] = self._lay_sha(path)
                    continue
                self._bao_quyen(st)
                raise LoiGuong(f"GitHub trả mã {st} khi ghi {ten}")


    def day_noi_tiep(self, ten, data, thong_diep):
        """Ghi sổ: chỉ ghi khi bản trên GitHub là PHẦN ĐẦU của data, không bao giờ ghi đè một lịch sử khác."""
        path = self._duong(ten)
        with self.khoa:
            sha = self._sha.get(path)
            if sha is None:
                xa = self.tai(ten)
                if xa is not None and not data.startswith(xa):
                    raise LoiGuongReNhanh("sổ trên GitHub không phải phần đầu của sổ máy chủ (rẽ nhánh): không ghi đè")
                sha = self.sha_blob(xa) if xa is not None else None
                self._sha[path] = sha
                if xa == data:
                    return
            if sha == self.sha_blob(data):
                return
            body = {"message": thong_diep, "content": base64.b64encode(data).decode("ascii"), "branch": self.nhanh}
            if sha:
                body["sha"] = sha
            st, b = self._goi("PUT", path, body)
            if st in (200, 201):
                self._sha[path] = json.loads(b)["content"]["sha"]
                return
            if st in (409, 422):
                self._sha.pop(path, None)
                raise LoiGuong("sổ trên GitHub vừa đổi ở nơi khác; lần sau sẽ tải về so trước khi ghi")
            self._bao_quyen(st)
            raise LoiGuong(f"GitHub trả mã {st} khi ghi {ten}")


class LoiGuongReNhanh(LoiGuong):
    pass


class DongBoNen:
    """Đẩy tệp lên GitHub ở một luồng nền, tệp sổ luôn đẩy sau cùng; lỗi thì thử lại thưa dần (tối đa 5 phút)."""

    def __init__(self, guong, khi_re_nhanh=None):
        self.guong = guong
        self.khi_re_nhanh = khi_re_nhanh
        self.hang = {}
        self.dk = threading.Condition()
        self.khoa = threading.Lock()
        self.da_day = {}
        self.loi = None
        self.luc_ok = None
        self.dung = False
        self.luong = threading.Thread(target=self._chay, name="dong-bo-github", daemon=True)

    def bat_dau(self):
        self.luong.start()

    def thoi(self):
        with self.dk:
            self.dung = True
            self.dk.notify_all()

    def them(self, ten, lay_bytes, thong_diep):
        with self.dk:
            self.hang[ten] = (lay_bytes, thong_diep)
            self.dk.notify_all()

    def con_cho(self):
        with self.dk:
            return len(self.hang)

    def _day_mot(self, ten, lay_bytes, thong_diep):
        with self.khoa:
            b = lay_bytes()
            h = sha_bytes(b)
            if self.da_day.get(ten) == h:
                return
            try:
                (self.guong.day_noi_tiep if ten.endswith("nhat_ky.jsonl") else self.guong.day)(ten, b, thong_diep)
            except LoiGuongReNhanh:
                if self.khi_re_nhanh:
                    self.khi_re_nhanh()
                raise
            self.da_day[ten] = h
            self.luc_ok = bay_gio()
            self.loi = None

    def day_ngay(self, ten, lay_bytes, thong_diep):
        """Đẩy ngay trong luồng đang gọi (dùng cho mã cam kết). Lỗi thì xếp hàng đẩy lại sau và trả False."""
        try:
            self._day_mot(ten, lay_bytes, thong_diep)
            return True
        except Exception as e:
            self.loi = str(e)
            self.them(ten, lay_bytes, thong_diep)
            return False

    def _chay(self):
        cho = 2
        while True:
            with self.dk:
                while not self.hang and not self.dung:
                    self.dk.wait(timeout=30)
                if self.dung:
                    return
                viec = dict(self.hang)
                self.hang.clear()
            co_loi = False
            for ten in sorted(viec, key=lambda t: t.endswith("nhat_ky.jsonl")):
                lay, td = viec[ten]
                try:
                    self._day_mot(ten, lay, td)
                except Exception as e:
                    self.loi = f"{e}"
                    co_loi = True
                    with self.dk:
                        self.hang.setdefault(ten, (lay, td))
            if co_loi:
                with self.dk:
                    self.dk.wait(timeout=cho)
                cho = min(cho * 2, 300)
            else:
                cho = 2
                time.sleep(0.2)
