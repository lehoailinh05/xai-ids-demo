# -*- coding: utf-8 -*-
"""CHỖ KẾT NỐI QUA HTTP: các địa chỉ /exam/... để hệ thống khác gọi vào phòng thi (cùng phòng với trang demo).

Gắn vào demo bằng st.App (Streamlit >= 1.57):  app = st.App("app_dashboard.py", routes=ROUTES)  (xem app_web.py),
hoặc chạy riêng:  uvicorn phong_thi_kin.api:app
  GET  /exam/thong-tin                      thông tin phòng: mô hình, mã niêm phong, kho, sổ
  POST /exam/nop-de                         thân yêu cầu = tệp CSV/Parquet (hoặc form có trường "tep");
                                            tham số: ten_tep, ghi_chu, nguoi_nop, cong_khai=1
  POST /exam/boc-de                         {"nguoi_boc": "...", "ma_vao": "..."} -> mã cam kết c
  POST /exam/boc-de/{ma}/chuoi              {"t": "chuỗi của bạn"} -> giấy chứng nhận
  POST /exam/boc-de/{ma}/huy                hủy lượt đang chờ chuỗi (công bố r)
  GET  /exam/thi                            danh sách các lần thi
  GET  /exam/thi/{ma}                       giấy chứng nhận JSON;  GET /exam/giay/{ma}  bản chữ
  GET  /exam/so/nhat_ky.jsonl | niem_phong.json | bang_ke.json | phong.json      sổ và các tệp niêm phong
  GET  /exam/so/du_doan/{tệp} | de_da_boc/{tệp} | de_nop/{tệp}                    tệp phụ để kiểm tra lại
  GET  /exam/tai/mo-hinh/{tên}              tệp mô hình gốc (để tự chấm lại)
  GET  /exam/kiem-tra                       chạy script kiểm tra độc lập trên sổ hiện tại
"""
import os
import re
import sys

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from .chung import LoiPhong
from .kiem import chay_kiem_tra, lay_tep_cua  # noqa: F401
from .phong import HAN_BOC, HAN_NOP, lay_phong

CORS = {"Access-Control-Allow-Origin": "*", "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
        "Access-Control-Allow-Headers": "Content-Type"}
TEN_TEP = re.compile(r"^[A-Za-z0-9_.\-]{1,120}$")


def _json(obj, st=200):
    return JSONResponse(obj, status_code=st, headers=CORS)


def _tep(b, ten, kieu="application/octet-stream"):
    if b is None:
        return _json({"loi": "Không có tệp này (hoặc tệp chưa được công khai)."}, 404)
    return Response(b, media_type=kieu, headers=dict(CORS, **{"Content-Disposition": f'attachment; filename="{ten}"'}))


def _ip(request):
    h = request.headers
    x = h.get("cf-connecting-ip") or (h.get("x-forwarded-for") or "").split(",")[0].strip()
    return x or (request.client.host if request.client else "?")


def bat_loi(fn):
    async def boc(request):
        try:
            return await fn(request)
        except LoiPhong as e:
            return _json({"loi": e.thong_bao}, e.ma_http)
        except Exception as e:  # không để lộ chi tiết máy chủ
            print(f"[phong_thi api] lỗi {type(e).__name__}: {e}", file=sys.stderr)
            return _json({"loi": f"Lỗi máy chủ ({type(e).__name__})."}, 500)
    return boc


async def _than_json(request):
    try:
        x = await request.json()
        return x if isinstance(x, dict) else {}
    except Exception:
        return {}


@bat_loi
async def thong_tin(request):
    p = await run_in_threadpool(lay_phong)
    return _json(p.thong_tin())


@bat_loi
async def ds_thi(request):
    return _json((await run_in_threadpool(lay_phong)).danh_sach())


@bat_loi
async def mot_thi(request):
    return _json((await run_in_threadpool(lay_phong)).giay(request.path_params["ma"]))


@bat_loi
async def giay_chu(request):
    p = await run_in_threadpool(lay_phong)
    return Response(p.giay_txt(request.path_params["ma"]), media_type="text/plain; charset=utf-8", headers=CORS)


@bat_loi
async def nop_de(request):
    p = await run_in_threadpool(lay_phong)
    toi_da = p.gioi_han["dung_luong_mb"] * 1024 * 1024
    if int(request.headers.get("content-length") or 0) > toi_da + 65536:
        raise LoiPhong(f"Tệp lớn hơn {p.gioi_han['dung_luong_mb']} MB.", 413)
    HAN_NOP.dung(_ip(request))
    q = dict(request.query_params)
    if request.headers.get("content-type", "").startswith("multipart/form-data"):
        form = await request.form(max_files=1, max_fields=10)
        tep = form.get("tep")
        if tep is None or not hasattr(tep, "read"):
            raise LoiPhong("Form phải có trường tệp tên 'tep'.")
        data = await tep.read()
        q.setdefault("ten_tep", tep.filename or "")
        for k in ("ghi_chu", "nguoi_nop", "cong_khai"):
            if k in form:
                q[k] = str(form[k])
    else:
        data = bytearray()
        async for k in request.stream():
            data += k
            if len(data) > toi_da:
                raise LoiPhong(f"Tệp lớn hơn {p.gioi_han['dung_luong_mb']} MB.", 413)
        data = bytes(data)
    cong_khai = str(q.get("cong_khai", "")).lower() in ("1", "true", "co", "có", "yes", "on")
    g = await run_in_threadpool(p.nop_de, data, q.get("ten_tep", ""), q.get("ghi_chu", ""), q.get("nguoi_nop", ""),
                                cong_khai)
    return _json(g)


@bat_loi
async def boc_de(request):
    p = await run_in_threadpool(lay_phong)
    HAN_BOC.dung(_ip(request))
    b = await _than_json(request)
    return _json(await run_in_threadpool(p.bat_dau_boc, b.get("ma_vao"), b.get("nguoi_boc", "")))


@bat_loi
async def gui_chuoi(request):
    p = await run_in_threadpool(lay_phong)
    b = await _than_json(request)
    return _json(await run_in_threadpool(p.nhan_chuoi, request.path_params["ma"], b.get("t")))


@bat_loi
async def huy_luot(request):
    p = await run_in_threadpool(lay_phong)
    return _json(await run_in_threadpool(p.huy_luot, request.path_params["ma"]))


@bat_loi
async def tep_so(request):
    p = await run_in_threadpool(lay_phong)
    ten = request.path_params["ten"]
    if ten == "nhat_ky.jsonl":
        return _tep(p.so.van_ban(), ten, "application/x-ndjson; charset=utf-8")
    b = {"niem_phong.json": p.niem_phong_bytes, "bang_ke.json": p.bang_ke_bytes, "phong.json": p.phong_bytes}.get(ten)
    return _tep(b, ten, "application/json; charset=utf-8")


@bat_loi
async def tep_phu(request):
    p = await run_in_threadpool(lay_phong)
    loai, ten = request.path_params["loai"], request.path_params["ten"]
    if not TEN_TEP.match(ten):
        raise LoiPhong("Tên tệp không hợp lệ.", 400)
    if loai == "du_doan" and ten.endswith(".csv.gz") and "__" in ten:
        ma, mh = ten[:-7].split("__", 1)
        b = await run_in_threadpool(p.tep_du_doan, ma, mh)
    elif loai == "de_da_boc":
        de = ten.split(".")[0]
        b = await run_in_threadpool(p.tep_de_da_boc, de)
        if b is not None and os.path.basename(p.de[de]["tep"]) != ten:
            b = None
    elif loai == "de_nop":
        b = await run_in_threadpool(p.tep_nop_cong_khai, ten.split(".")[0])
    else:
        b = None
    return _tep(b, ten)


@bat_loi
async def tai_mo_hinh(request):
    p = await run_in_threadpool(lay_phong)
    ten = request.path_params["ten"]
    return _tep(await run_in_threadpool(p.tep_mo_hinh, ten), f"model_{ten}.joblib")


@bat_loi
async def kiem_tra(request):
    p = await run_in_threadpool(lay_phong)
    kq = await run_in_threadpool(chay_kiem_tra, p, request.query_params.get("ma_dau_so"))
    return _json({"ket_qua": [{"muc": m, "ket_qua": k, "chi_tiet": c} for m, k, c in kq.dong],
                  "dat": kq.dem("ĐẠT"), "sai": kq.dem("SAI"), "luu_y": kq.dem("LƯU Ý")})


async def cho_phep(request):
    return Response(status_code=204, headers=CORS)


ROUTES = [
    Route("/exam/thong-tin", thong_tin, methods=["GET"]),
    Route("/exam/thi", ds_thi, methods=["GET"]),
    Route("/exam/thi/{ma}", mot_thi, methods=["GET"]),
    Route("/exam/giay/{ma}", giay_chu, methods=["GET"]),
    Route("/exam/nop-de", nop_de, methods=["POST"]),
    Route("/exam/boc-de", boc_de, methods=["POST"]),
    Route("/exam/boc-de/{ma}/chuoi", gui_chuoi, methods=["POST"]),
    Route("/exam/boc-de/{ma}/huy", huy_luot, methods=["POST"]),
    Route("/exam/so/{ten}", tep_so, methods=["GET"]),
    Route("/exam/so/{loai}/{ten}", tep_phu, methods=["GET"]),
    Route("/exam/tai/mo-hinh/{ten}", tai_mo_hinh, methods=["GET"]),
    Route("/exam/kiem-tra", kiem_tra, methods=["GET"]),
    Route("/exam/{duong:path}", cho_phep, methods=["OPTIONS"]),
]

app = Starlette(routes=ROUTES)
