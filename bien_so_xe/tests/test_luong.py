"""Các tình huống ở cổng, chạy qua cả nhan_bien_video.py lẫn cong.py rồi đếm số dòng trong sổ.

Khung hình rộng 1000, vạch A ở 300, vạch B ở 650. Mỗi đoạn là một hàm nhận giây bắt đầu, trả về các khung hình.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import nhan_bien_video
from cong import Cong, chay
from nhan_bien import VatThe
from so_xe import SoXe
from test_video import bang

ANH = np.zeros((400, 1000, 3), np.uint8)
P, Q, GAN_P = "59X123456", "51F67890", "59X123457"
XE_DAP, XE_MAY, O_TO = 1, 3, 2
BUOC = 0.2


def khung(giay, *ds):
    """ds: (tâm xe, biển số, độ chắc, loại xe). Biển là None thì chỉ thấy xe."""
    vat, bien = [], []
    for x, chu, conf, lop in ds:
        v = VatThe(lop, 0.9, (x - 100, 60, x + 100, 380))
        vat.append(v)
        if chu is not None:
            bien.append({"hop": (x - 40, 250, x + 40, 290), "conf": 0.9, "xe": v, "ly_do": "", "bang": bang(chu, conf),
                         "chu": chu, "conf_chu": conf, "chac": conf >= 0.7})
    return giay, vat, bien


def di(x0, x1, giay=2.4, chu=P, conf=0.95, lop=XE_MAY, buoc=BUOC):
    n = round(giay / buoc)
    return lambda t: [khung(t + i * buoc, (x0 + (x1 - x0) * i / max(n - 1, 1), chu, conf, lop)) for i in range(n)]


def dung(x, giay, **kw):
    return di(x, x, giay, **kw)


def rung(x, giay, chu=P, lop=XE_MAY):
    return lambda t: [khung(t + i * BUOC, (x + (-1) ** i * 12, chu, 0.95, lop)) for i in range(round(giay / BUOC))]


def trong(giay):
    return lambda t: [khung(t + i * BUOC) for i in range(round(giay / BUOC))]


def mat_hinh(giay):
    return lambda t: [(t + i, None, None) for i in range(giay)]


def cung_luc(a, b):
    """Hai đoạn dài bằng nhau diễn ra cùng lúc."""
    return lambda t: [(x[0], x[1] + y[1], x[2] + y[2]) for x, y in zip(a(t), b(t), strict=True)]


def noi(*doan):
    kq, t = [], 0.0
    for d in (*doan, trong(2)):
        kq += d(t)
        t = kq[-1][0] + BUOC
    return kq


def qua_video(so, cac_khung, huong="vao"):
    dang = {}

    class CameraGia:
        def __init__(self, *_):
            pass

        def cac_khung(self):
            for t, vat, bien in cac_khung:
                dang["kq"] = vat, bien
                yield t, None if vat is None else ANH
            raise KeyboardInterrupt

    class NguonGia:
        def isOpened(self):
            return True

    with pytest.MonkeyPatch.context() as m:
        m.setattr(nhan_bien_video, "Camera", CameraGia)
        m.setattr(nhan_bien_video, "mo_nguon", lambda nguon: NguonGia())
        nhan_bien_video.chay_camera(lambda anh: dang["kq"], 0, huong, so)


def qua_cong(so, cac_khung, huong="vao"):
    kq = iter([(vat, bien) for _, vat, bien in cac_khung if vat is not None])
    for _ in chay(lambda anh: next(kq), Cong("x", 0.3, 0.65, huong), ((t, None if vat is None else ANH) for t, vat, _ in cac_khung), so):
        pass


def dong(so):
    """Mỗi dòng trong sổ: biển số, thêm dấu ? nếu cần người trực xem lại."""
    return [d.bien + ("" if d.chac else "?") for d in so.bang().itertuples()]


VAO, RA = di(100, 500), di(500, 900)
TRUOC, SAU = {"chu": None}, {"chu": Q}
# tên: (các đoạn, sổ của nhan_bien_video.py, sổ của cong.py)
TINH_HUONG = {
    "chạy thẳng qua": ([di(100, 900, 5)], [P], [P]),
    "chạy rất nhanh": ([di(100, 900, 1)], [P], [P]),
    "dừng một phút ở cổng": ([VAO, dung(500, 60), RA], [P], [P]),
    "dừng, bị che 3 giây": ([VAO, dung(500, 10), trong(3), dung(500, 10), RA], [P], [P]),
    "dừng, bị che nhiều lần": ([VAO, *[dung(500, 4), trong(4)] * 5, RA], [P], [P]),
    "dừng, bị che một phút": ([VAO, dung(500, 10), trong(60), dung(500, 10), RA], [P], [P + "?"]),
    "dừng, chỉ biển bị che": ([VAO, dung(500, 5), dung(500, 20, chu=None), dung(500, 5), RA], [P], [P]),
    "dừng ngay vạch A": ([di(100, 300), rung(300, 20), di(300, 900)], [P], [P]),
    "dừng ngay vạch B": ([di(100, 650), rung(650, 20), di(650, 900)], [P], [P]),
    "dừng ở vạch B, bị che": ([di(100, 650), rung(650, 5), trong(5), rung(650, 5), di(650, 900)], [P], [P]),
    "đậu lại trước vạch A rồi mới vào": ([di(50, 200), dung(200, 40), trong(20), dung(200, 5), di(200, 900, 4)], [P], [P]),
    "vào hẳn rồi đậu trong khung hình": ([di(100, 800, 4), dung(800, 60), trong(50), dung(800, 60)], [P], [P]),
    "mất dấu lúc đang chạy": ([di(100, 400), trong(2), di(700, 900)], [P], [P]),
    "tới cổng rồi mất dấu luôn": ([VAO, dung(500, 5), trong(60)], [P], [P + "?"]),
    "lùi ra không vào nữa": ([VAO, dung(500, 5), di(500, 100), trong(60)], [P], []),
    "lùi ra rồi vào lại": ([VAO, di(500, 100), di(100, 900, 4)], [P], [P]),
    "đi ngược chiều": ([di(900, 100, 4)], [P], []),
    "đi ngược, dừng, bị che": ([di(900, 500), dung(500, 5), trong(5), dung(500, 5), di(500, 100)], [P], []),
    "đậu sẵn giữa hai vạch rồi đi vào": ([dung(480, 5), di(480, 900)], [P], [P + "?"]),
    "đậu sẵn ở vạch B cả buổi": ([rung(640, 60)], [P], []),
    "xe sau tới sát xe trước": ([cung_luc(VAO, trong(2.4)), cung_luc(dung(500, 10), di(100, 260, 10, **SAU)), cung_luc(RA, di(260, 500, **SAU)), di(500, 900, **SAU)], [P, Q], [P, Q]),
    "xe sau dừng đúng chỗ xe trước": ([VAO, dung(500, 10), RA, trong(2), di(100, 500, **SAU), dung(500, 10, **SAU), di(500, 900, **SAU)], [P, Q], [P, Q]),
    "hai xe biển lệch một số": ([VAO, dung(500, 5), RA, trong(2), di(100, 500, chu=GAN_P), dung(500, 5, chu=GAN_P), di(500, 900, chu=GAN_P)], [P, GAN_P], [P, GAN_P]),
    "có xe khác đậu sẵn bên trong": ([cung_luc(di(100, 560, 5), dung(850, 5, chu=Q, lop=O_TO)), cung_luc(di(560, 700, 5), dung(850, 5, chu=Q, lop=O_TO))], [P, Q], [P]),
    "đọc chưa chắc, dừng lâu": ([di(100, 500, conf=0.5), dung(500, 30, conf=0.5), di(500, 900, conf=0.5)], [P + "?"], [P + "?"]),
    "lúc đầu mờ, dừng lại thì rõ": ([di(100, 500, conf=0.5), dung(500, 12, conf=0.5), dung(500, 20), RA], [P], [P]),
    "xe đạp không biển": ([di(100, 900, 4, chu=None, lop=XE_DAP)], ["?"], ["?"]),
    "xe đạp dừng, bị che": ([di(100, 500, chu=None, lop=XE_DAP), dung(500, 10, chu=None, lop=XE_DAP), trong(3), dung(500, 10, chu=None, lop=XE_DAP), di(500, 900, chu=None, lop=XE_DAP)], ["?"], ["?"]),
    "xe đạp mất dấu lúc đang chạy": ([di(100, 400, chu=None, lop=XE_DAP), trong(2), di(600, 900, chu=None, lop=XE_DAP)], ["?"], ["?"]),
    "xe sau chạy chậm, dừng chỗ xe trước, máy chậm": ([di(100, 900, 4, buoc=0.4), trong(5), di(60, 530, 1.6, chu=Q, buoc=0.4), dung(530, 8, chu=Q, buoc=0.4), di(530, 900, chu=Q, buoc=0.4)], [P, Q], [P, Q]),
    "hai xe đạp nối nhau": ([di(100, 900, 4, chu=None, lop=XE_DAP), trong(3), di(100, 900, 4, chu=None, lop=XE_DAP)], ["?", "?"], ["?", "?"]),
    "biển bị che lúc vào, sau mới thấy": ([di(100, 500, **TRUOC), dung(500, 5, **TRUOC), trong(3), dung(500, 5), RA], [P], [P]),
    "mất hình 5 giây lúc xe dừng": ([VAO, dung(500, 5), mat_hinh(5), dung(500, 5), RA], [P], [P]),
    "mất hình, lúc có lại thì xe đã đi": ([VAO, dung(500, 5), mat_hinh(60), trong(5)], [P], [P + "?"]),
    "hình chập chờn": ([VAO, *[dung(500, 1), mat_hinh(1)] * 6, RA], [P], [P]),
    "máy chậm, 1,6 giây một khung": ([di(100, 900, 32, buoc=1.6)], [P], [P]),
    "quay lại sau năm phút": ([di(100, 900, 4), trong(300), di(100, 900, 4)], [P, P], [P, P + "?"]),
}


@pytest.mark.parametrize("ten", TINH_HUONG)
def test_so_dong_trong_so(ten, tmp_path):
    doan, video, cong = TINH_HUONG[ten]
    for chay_thu, mong, thu_muc in ((qua_video, video, "video"), (qua_cong, cong, "cong")):
        so = SoXe(tmp_path / thu_muc)
        chay_thu(so, noi(*doan))
        assert sorted(dong(so)) == sorted(mong), thu_muc


def test_tat_mo_lai_chuong_trinh_khong_ghi_lai_xe_dang_dau(tmp_path):
    so = SoXe(tmp_path)
    qua_video(so, noi(VAO, dung(500, 5)))
    anh = so.bang().loc[0, "anh"]
    qua_video(so, noi(dung(500, 20), trong(5), dung(500, 5), RA))
    assert dong(so) == [P] and so.bang().loc[0, "anh"] == anh
    qua_video(so, noi(trong(2), di(100, 900, 4)))  # xe từ ngoài vào thì vẫn là lượt mới
    assert dong(so) == [P, P]


def test_da_ra_cong_kia_thi_vao_lai_la_luot_moi(tmp_path):
    so = SoXe(tmp_path)
    qua_video(so, noi(VAO, dung(500, 5)))
    qua_video(so, noi(dung(500, 5)), huong="ra")
    qua_video(so, noi(dung(500, 5)))
    assert list(so.bang()["huong"]) == ["vao", "ra", "vao"]


def test_nguoi_truc_sua_trong_luc_xe_con_dung(tmp_path):
    """Xe đọc chưa chắc dừng ở cổng thì có dòng ngay, người trực sửa rồi thì camera không ghi đè."""
    so = SoXe(tmp_path)

    def cac_khung():
        yield from di(100, 500, conf=0.5)(0)
        yield from dung(500, 20, conf=0.5)(3)
        assert dong(so) == [P + "?"]
        so.sua(1, Q)
        yield from dung(500, 10)(24)
        yield from trong(2)(35)

    qua_video(so, cac_khung())
    assert dong(so) == [Q]


def test_day_o_dia_van_chay_tiep(tmp_path, capsys):
    so = SoXe(tmp_path)
    (tmp_path / "anh").write_text("không tạo được thư mục ảnh")
    qua_video(so, noi(di(100, 900, 4), trong(2), di(100, 900, 4, chu=Q)))
    assert dong(so) == [P, Q]
    assert "Không lưu được ảnh" in capsys.readouterr().out


def test_dau_ca_ngay_khong_ton_them_bo_nho():
    vet = nhan_bien_video.VetBien((0, 0, 1, 1), 0, 0)
    (_, _, (b,)) = khung(0, (500, P, 0.95, XE_MAY))
    for t in range(2000):
        vet.them(b, t)
    assert len(vet.conf[P]) == nhan_bien_video.SO_NHO and vet.chac
