import sys
from contextlib import closing
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_video import bang, bien

from chat_luong import nan, nap_diem
from cong import Cong, chay, mau_xe
from danh_gia_cong import do
from nhan_bien import NhanBien, VatThe
from nhan_bien_video import GhiSo, TheoDoi, ghi_duoc
from so_xe import SoXe

SO = "30A12345"
ANH = np.zeros((200, 400, 3), np.uint8)


def lap(xs, chu=SO, a=0.3, b=0.65, so=None, giay=0.1):
    cong = Cong("x", a, b, "vao")
    it = iter(xs)

    def may(anh):
        x = next(it)
        xe = VatThe(3, 0.95, (x - 70, 20, x + 70, 180))
        return [xe], [dict(bien(x - 40, chu), xe=xe)] if chu else []

    return [e for ds, _ in chay(may, cong, enumerate_anh(xs, giay), so) for e in ds]


def enumerate_anh(xs, giay=0.1):
    return ((i * giay, ANH) for i in range(len(xs)))


DUONG = list(range(80, 321, 10))


def test_bytetrack_qua_cong(tmp_path):
    so = SoXe(tmp_path)
    ds = lap(DUONG, so=so)
    assert len(ds) == 1 and ds[0]["chac"] and ds[0]["bien"] == SO
    assert len(so.bang()) == 1
    assert (tmp_path / so.bang().iloc[0].anh).exists()
    assert not lap(DUONG[::-1])
    assert len(lap(DUONG[::-1], a=0.65, b=0.3)) == 1
    assert not lap(DUONG[:14] + DUONG[:14][::-1])
    assert not lap([100] * 30)
    assert not lap(DUONG, "")[0]["chac"]


def test_may_cham_van_ghi():
    (e,) = lap(DUONG, giay=1.6)
    assert e["chac"] and e["bien"] == SO
    assert not lap(DUONG, giay=6)


def test_mat_dau_xe_thi_bo():
    cong = Cong("x", 0.3, 0.65, "vao")
    xe = VatThe(3, 0.95, (30, 20, 170, 180))
    list(cong.cap_nhat(0, ANH, [xe], []))
    assert cong.ds
    list(cong.cap_nhat(0.5, ANH, [], []))
    list(cong.cap_nhat(1.2, ANH, [], []))
    assert not cong.ds


def test_hai_xe_doc_trung():
    td = TheoDoi()
    for t in (0, 0.1):
        a, b = td.cap_nhat([bien(0, SO), bien(200, SO)], t)
    assert not GhiSo.cung_luot(a, b)
    assert len(td.ket_qua()) == 2


def test_chat_luong_thap_chua_du():
    td = TheoDoi()
    for t, q in enumerate([0.9, 0.3, 0.9]):
        (v,) = td.cap_nhat([dict(bien(20, SO), chat_luong=q)], t)
        assert ghi_duoc(v) == (t == 2)


def test_mau_va_nhat_ky(tmp_path):
    so = SoXe(tmp_path)
    mau = mau_xe(ANH, (0, 0, 200, 200))
    trang = mau_xe(ANH + 250, (0, 0, 200, 200))

    def ghi(h, m):
        return so.ghi_cong(h, SO, True, "xe may", m, datetime.now())

    ghi("vao", mau)
    assert not ghi("ra", mau)[1]
    ghi("vao", mau)
    ma, ly_do = ghi("ra", trang)
    assert ly_do == "khác màu" and not so.bang().iloc[-1].chac
    so.sua(ma, SO)
    so.bo(ma)
    with closing(so._mo()) as db:
        assert db.execute("SELECT count(*) FROM nhat_ky").fetchone()[0] == 2


def test_danh_gia():
    nhan = pd.DataFrame({"giay": [1, 4, 9], "huong": ["vao"] * 3, "bien": [SO] * 3})
    ds = pd.DataFrame(
        {
            "giay": [1, 1.2, 4, 9],
            "huong": ["vao"] * 3 + ["ra"],
            "bien": [SO, SO, "30A12346", SO],
            "chac": [True, False, True, True],
        }
    )
    d = do(nhan, ds)
    assert d["tu_dong_dung"] == 1 and d["tu_dong_sai"] == 2
    assert d["sot"] == 1 and d["thua"] == 2 and d["nghi_trung"] == 1
    assert do(nhan, ds.iloc[:0])["sot"] == 3


def test_nan_va_doc_lai():
    a = ANH.copy()
    cv2.fillConvexPoly(a, np.int32([[22, 35], [371, 10], [380, 180], [10, 160]]), (255,) * 3)
    assert not np.array_equal(nan(a), a[:, :, 0])
    assert np.array_equal(nan(ANH), ANH[:, :, 0])
    may = object.__new__(NhanBien)
    may.thu_lai = True
    may.diem_anh = nap_diem(Path(__file__).resolve().parents[1] / "chat_luong.json")

    class Doc:
        ds = iter([bang(SO, 0.6), bang(SO, 0.98)])

        def xac_suat(self, anh):
            return [next(self.ds)]

    may.doc = Doc()
    b = {"hop": (0, 0, 400, 200)}
    may.doc_chu(a, [b])
    assert b["conf_chu"] == pytest.approx(0.79)
    assert 0 < b["chat_luong"] <= 1


def test_cho_duyet_khong_dong_phien(tmp_path):
    import sqlite3

    from so_xe import con_trong_bai, ghep_luot

    so = SoXe(tmp_path)
    for h, a in [("vao", ANH), ("ra", ANH + 250)]:
        ma, _ = so.ghi_cong(h, SO, True, "xe may", mau_xe(a, (0, 0, 200, 200)), datetime.now())
    assert len(con_trong_bai(ghep_luot(so.bang()))) == 1
    so.sua(ma, SO)
    assert con_trong_bai(ghep_luot(so.bang())).empty
    ban = tmp_path / "ban.db"
    so.sao_luu(ban)
    with pytest.raises(FileExistsError):
        so.sao_luu(ban)
    with closing(sqlite3.connect(ban)) as db:
        assert db.execute("SELECT count(*) FROM qua_cong").fetchone()[0] == 2


def test_onnx(tmp_path):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    from doc_bien import DocBien
    from doc_onnx import xuat

    xuat(DocBien(), tmp_path / "thu.onnx")


def test_hai_xe_song_song_va_mat_camera():
    def ds(t, a):
        xe, cac_bien = [], []
        for x, chu in [(80, SO), (240, "30A12346")]:
            y = 50 + t * 100
            v = VatThe(3, 0.94, (x - 40, y - 40, x + 40, y + 40))
            xe.append(v)
            cac_bien.append(dict(bien(x - 40, chu), xe=v))
        return xe, cac_bien

    for ngat in [False, True]:
        c = Cong("y", 0.35, 0.65, "vao")
        kq = []
        for i in range(11):
            t = i / 10
            a = None if ngat and i == 5 else ANH
            kq.extend(e for e, *_ in c.cap_nhat(t, a, *ds(t, a)))
        if ngat:
            assert not kq
        else:
            assert {e["bien"] for e in kq} == {SO, "30A12346"}
            assert len({e["id"] for e in kq}) == 2


def test_vao_trung_can_xem(tmp_path):
    so = SoXe(tmp_path)
    mau = mau_xe(ANH, (0, 0, 200, 200))
    for lan in (0, 1):
        _, ly_do = so.ghi_cong("vao", SO, True, "xe may", mau, datetime.now())
        assert bool(ly_do) == bool(lan)
    assert list(so.bang().chac) == [True, False]
