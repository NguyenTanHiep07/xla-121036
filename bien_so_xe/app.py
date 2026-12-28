"""Web cục bộ. Chạy python app.py trong thư mục bien_so_xe."""
import argparse
import base64
import io
import json
import threading
import webbrowser
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from time import perf_counter
from urllib.parse import parse_qs, urlsplit
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image, ImageOps

from doc_bien import ten_mo
from nhan_bien import NhanBien, XE, XE_DAP, cat, ten_loai
from so_xe import SoXe, THU_MUC
from trang_so import TEN_LOAI, anh_cua, chi_tiet, doc_so, ghi_so

GOC = Path(__file__).resolve().parent
WEB = GOC / "web"
MAU = GOC / "du_lieu/nghien_cuu/raidendg.zip"
ANH_MAU = [13, 92, 72, 29, 107]
TINH = {"/": ("index.html", "text/html; charset=utf-8"), "/app.js": ("app.js", "text/javascript"),
        "/style.css": ("style.css", "text/css"), "/xe.svg": ("xe.svg", "image/svg+xml")}
KHOA = threading.Lock()


def mo_anh(tep):
    try:
        with Image.open(tep, formats=("JPEG", "PNG", "WEBP")) as a:
            if a.width*a.height > 40_000_000:
                raise ValueError("Ảnh quá lớn, tối đa 40 triệu điểm ảnh.")
            a.thumbnail((1920, 1920))
            return cv2.cvtColor(np.asarray(ImageOps.exif_transpose(a).convert("RGB")), cv2.COLOR_RGB2BGR)
    except (OSError, SyntaxError, Image.DecompressionBombError) as e:
        raise ValueError("Không đọc được ảnh. Hãy dùng JPG, PNG hoặc WebP.") from e


def jpeg(a):
    return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", a)[1]).decode("ascii")


@lru_cache(maxsize=1)
def nap_may(bien, doc, nen, xe, sua_luc):
    return NhanBien(bien, model_xe=str(xe), model_doc=doc, model_nen=nen)


def nhan_dien(anh, cau_hinh):
    bien, doc, nen, xe = cau_hinh
    duong_dan = [bien, doc, nen, xe, ten_mo(doc)]
    if not all(t.is_file() for t in duong_dan[:4]):
        raise ValueError("Thiếu trọng số nhận diện. Kiểm tra cấu hình khi khởi động.")
    with KHOA:
        may = nap_may(*cau_hinh, tuple(t.stat().st_mtime_ns if t.is_file() else 0 for t in duong_dan))
        t = perf_counter()
        vat, ds = may(anh)
        ms = round((perf_counter()-t)*1000)
    # Không suy ra loại xe từ chuỗi ký tự trên biển.
    phuong_tien = [
        dict(hop=list(map(float, v.hop)), diem=float(v.conf), loai=TEN_LOAI[ten_loai(v)])
        for v in vat if v.lop in XE | XE_DAP and v.conf >= 0.5
        and not any(b["xe"] is v for b in ds)
    ]
    kq = []
    for b in ds:
        item = dict(hop=list(map(float, b["hop"])), diem=float(b["conf"]), ly_do=b["ly_do"])
        if b["xe"]:
            chac = bool(b["chac"] and b["conf"] >= 0.5 and b["xe"].conf >= 0.5)
            item.update(chu=b["chu"] if chac else "", chac=chac, doc=float(b["conf_chu"]),
                        diem_xe=float(b["xe"].conf),
                        loai=TEN_LOAI[ten_loai(b["xe"])], cat=jpeg(cat(anh, b["hop"])),
                        xe=list(map(float, b["xe"].hop)))
        kq.append(item)
    return dict(anh=jpeg(anh), bien=kq, xe_khac=phuong_tien, ms=ms)


class Trang(BaseHTTPRequestHandler):
    def gui(self, data, mime="application/json", status=200):
        if not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
        if mime.startswith("text/csv"):
            self.send_header("Content-Disposition", 'attachment; filename="luot_xe.csv"')
        self.end_headers()
        self.wfile.write(data)

    def xu_ly(self):
        sv = self.server
        host = self.headers.get("Host")
        if host not in (f"127.0.0.1:{sv.server_port}", f"localhost:{sv.server_port}"):
            return self.gui({"loi": "Chỉ truy cập cục bộ."}, status=403)
        url = urlsplit(self.path)
        p = url.path
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        if self.command == "POST":
            if self.headers.get("Origin", "http://"+host) != "http://"+host or self.headers.get("X-Noi-Bo") != "1":
                return self.gui({"loi": "Yêu cầu không hợp lệ."}, status=403)
            n = int(self.headers.get("Content-Length", 0))
            if n <= 0 or n > (50*1024**2 if p == "/api/doc" else 4096):
                return self.gui({"loi": "Kích thước dữ liệu không hợp lệ."}, status=413)
            raw = self.rfile.read(n)
            if p == "/api/doc":
                model = sv.models.get(q.get("model"))
                if not model:
                    raise ValueError("Chưa chọn mô hình.")
                return self.gui(nhan_dien(mo_anh(io.BytesIO(raw)), model))
            if p == "/api/so":
                return self.gui(ghi_so(sv.so, json.loads(raw)))
        elif p in TINH:
            ten, mime = TINH[p]
            return self.gui((WEB/ten).read_bytes(), mime)
        elif p == "/api/cau-hinh":
            return self.gui(dict(models=list(sv.models), loai=TEN_LOAI, mau=len(ANH_MAU) if MAU.is_file() else 0,
                                 so=sv.so.thu_muc.name, cho=int((~sv.so.bang().chac).sum())))
        elif p == "/api/mau" and MAU.is_file():
            i = int(q["i"])
            if 0 <= i < len(ANH_MAU):
                with ZipFile(MAU) as z:
                    return self.gui(z.read(sorted(z.namelist())[ANH_MAU[i]]), "image/jpeg")
        elif p in ("/api/so", "/api/csv"):
            csv = p.endswith("csv")
            return self.gui(doc_so(sv.so, q.get("nhom", "tatca"), q.get("tim", ""),
                                   int(q.get("trang", 1)), csv), "text/csv; charset=utf-8" if csv else "application/json")
        elif p in ("/api/luot", "/api/anh"):
            row = chi_tiet(sv.so, int(q["ma"]))
            anh = {k: anh_cua(sv.so, row, k) for k in ("anh", "anh_bien")}
            if p == "/api/luot":
                return self.gui({**row[["ma", "huong", "bien", "luc", "loai", "ly_do", "chac"]].to_dict(),
                                 **{k: bool(t) for k, t in anh.items()}})
            if tep := anh.get(q.get("cot")):
                return self.gui(tep.read_bytes(), "image/jpeg")
        self.gui({"loi": "Không tìm thấy."}, status=404)

    def do_GET(self):
        try:
            self.xu_ly()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (KeyError, TypeError, ValueError) as e:
            self.gui({"loi": str(e) if isinstance(e, ValueError) else "Kiểm tra lại dữ liệu."}, status=400)
        except Exception:
            self.server.handle_error(self.request, self.client_address)
            self.gui({"loi": "Không thể xử lý. Xem lỗi trong cửa sổ chạy app.py."}, status=500)

    do_POST = do_GET

    def log_message(self, *args):
        pass  # Không ghi nội dung tìm kiếm vào log.


def tao_may(port, so, bien, doc, nen, xe):
    sv = ThreadingHTTPServer(("127.0.0.1", port), Trang)
    sv.so = SoXe(so)
    sv.models = {"Mặc định": (bien, doc, nen, xe)}
    for ten, thu_muc in (("OCR v3", "thu_nho/v3"), ("OCR v4", "thu_nho/v4"),
                           ("OCR v5", "thu_nho/v5"), ("Kaggle", "kaggle_ocr")):
        t = GOC/"ket_qua"/thu_muc/"doc_bien.pt"
        if t.is_file() and ten_mo(t).is_file() and t.resolve() != doc.resolve():
            sv.models[ten] = (bien, t, nen, xe)
    return sv


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--so", type=Path, default=GOC/THU_MUC)
    ap.add_argument("--model", type=Path, default=GOC/"ket_qua/tim_bien/weights/best.pt")
    ap.add_argument("--model-doc", type=Path, default=GOC/"ket_qua/doc_bien/doc_bien.pt")
    ap.add_argument("--model-nen", type=Path, default=GOC/"ket_qua/nen/weights/best.pt")
    ap.add_argument("--model-xe", type=Path, default=GOC/"yolo26m.pt")
    ap.add_argument("--mo", action="store_true", help="Mở trang trong trình duyệt")
    a = ap.parse_args()
    with tao_may(a.port, a.so, a.model, a.model_doc, a.model_nen, a.model_xe) as sv:
        url = f"http://127.0.0.1:{sv.server_port}"
        print(f"Mở {url} • Ctrl+C để dừng", flush=True)
        if a.mo:
            webbrowser.open(url)
        try:
            sv.serve_forever()
        except KeyboardInterrupt:
            pass
