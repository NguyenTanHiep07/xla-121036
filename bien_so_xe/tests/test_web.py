import io
import json
import sys
from http.client import HTTPConnection
from pathlib import Path
from threading import Thread

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app


@pytest.fixture
def web(tmp_path):
    with app.tao_may(0, tmp_path, *(tmp_path/"stub.pt" for _ in range(4))) as sv:
        th = Thread(target=sv.serve_forever, daemon=True)
        th.start()
        def call(path, data=None, headers=None):
            http = HTTPConnection(*sv.server_address, timeout=4)
            if isinstance(data, dict):
                data = json.dumps(data)
            http.request("POST" if data is not None else "GET", path, data,
                         {"X-Noi-Bo": "1"} if headers is None else headers)
            r = http.getresponse()
            raw = r.read()
            http.close()
            return r.status, json.loads(raw) if r.getheader("Content-Type") == "application/json" else raw
        yield call, sv.so
        sv.shutdown()
        th.join()


def test_so_web(web):
    call, so = web
    assert call("/api/so")[1]["tong"] == 0
    assert call("/api/so", {"lenh":"them","loai":"xe may","bien":"29A-12345","huong":"vao"})[0] == 200
    assert call("/api/so?nhom=trong&tim=29a")[1]["dong"][0]["bien"] == "29A12345"
    ma = so.them("ra", "", False, "xe may")
    a = np.zeros((30, 40, 3), np.uint8)
    so.luu_anh(ma, a, a)
    assert call("/api/so?nhom=cho")[1]["tong"] == 1
    assert call(f"/api/luot?ma={ma}")[1]["anh_bien"]
    assert call(f"/api/anh?ma={ma}&cot=anh_bien")[1].startswith(b"\xff\xd8")
    assert call("/api/so", {"lenh":"sua","ma":ma,"bien":"29A12345"})[0] == 200
    assert call("/api/so?nhom=trong")[1]["tong"] == 0
    assert b"29A12345" in call("/api/csv?tim=29a")[1]
    assert call("/api/so", {"lenh":"bo","ma":ma})[0] == 200
    assert call("/api/so?nhom=trong")[1]["tong"] == 1


def test_chi_cuc_bo(web):
    call, so = web
    assert call("/", headers={"Host":"example.org"})[0] == 403
    assert call("/api/so", {}, {"Origin":"https://example.org", "X-Noi-Bo":"1"})[0] == 403
    assert call("/api/so", {}, {})[0] == 403
    assert call("/api/so", {"lenh":"them","bien":"---"})[0] == 400
    assert call("/../so_xe.db")[0] == 404
    assert call("/api/doc?model=foo", b"a")[0] == 400
    assert so.bang().empty


def test_anh_web(web, monkeypatch):
    call, so = web
    status, cfg = call("/api/cau-hinh")
    assert status == 200
    import urllib.parse
    path = "/api/doc?model=" + urllib.parse.quote(cfg["models"][0])
    assert call(path, b"khong phai anh")[0] == 400
    pic = io.BytesIO()
    Image.new("RGB", (3000, 1500)).save(pic, format="JPEG")
    monkeypatch.setattr(app, "nhan_dien", lambda a, c: {"shape": a.shape})
    assert call(path, pic.getvalue()) == (200, {"shape": [960, 1920, 3]})
    assert so.bang().empty
