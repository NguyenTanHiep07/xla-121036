import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app
from cham_xe import tong_hop
from kiem_tra_xe import xe_chinh
from nhan_bien import VatThe, xe_mang_bien


def test_uu_tien_xe_may_khi_hop_o_to_yeu():
    v = VatThe(3, .52, (0, 0, 120, 100))
    o = VatThe(2, .24, (0, 0, 60, 90))
    assert xe_mang_bien((10, 40, 38, 58), [v, o])[0] == v
    assert xe_chinh([o], []) == (None, None)
    assert xe_chinh([o, v], []) == (v, None)


@pytest.mark.parametrize("diem_xe,diem_bien,doc,cho_hien", [
    (.9, .87, False, False), (.9, .26, True, False),
    (.14, .91, True, False), (.9, .90, True, True),
])
def test_kiem_tra_tung_buoc(tmp_path, monkeypatch, diem_xe, diem_bien, doc, cho_hien):
    v = VatThe(3, diem_xe, (0, 0, 120, 100))
    b = dict(hop=(10, 40, 38, 58), xe=v, conf=diem_bien, ly_do="", chu="51A12345",
             chac=doc, conf_chu=.9 if doc else .2)
    monkeypatch.setattr(app, "nap_may", lambda *args: lambda a: ([v], [b]))
    f = tmp_path/"doc_bien.pt"
    f.touch()
    out = app.nhan_dien(np.zeros((100, 120, 3), dtype=np.uint8), (f,)*4)
    assert not out["xe_khac"]
    r = out["bien"][0]
    assert bool(r["chu"]) == r["chac"] == cho_hien
    assert r["loai"] == "Xe máy" and r["diem_xe"] == diem_xe


def test_xe_khong_bien(tmp_path, monkeypatch):
    v = VatThe(7, .82, (1, 2, 30, 40))
    monkeypatch.setattr(app, "nap_may", lambda *args: lambda a: ([v], []))
    f = tmp_path/"doc_bien.pt"
    f.touch()
    out = app.nhan_dien(np.zeros((50, 60, 3), dtype=np.uint8), (f,)*4)
    assert out["bien"] == []
    assert out["xe_khac"][0]["loai"] == "Xe tải"


def test_tinh_ca_anh_sot_va_khong_tinh_anh_mat_chu():
    b = pd.DataFrame([
        ("dem", 3, 3, "ABC", "ABC", 1, .8, .8, True),
        ("dem", 3, 2, "ABC", "ABC", 1, .1, .9, True),
        ("dem", 3, 0, "ABC", "", 0, 0, 0, False),
        ("dem", 3, 3, "", "ABC", 1, .9, .8, False),
        ("roi", 0, 0, "", "", 0, 0, 0, False),
    ], columns="nhom lop loai chu doc so_bien diem_xe diem_bien chac".split())
    t = tong_hop(b)
    assert t.loc["dem", "phan_tram"] == 33.33
    assert t.loc["dem", "hien"] == 1
    assert t.loc["dem", "chac_sai"] == 1
    assert pd.isna(t.loc["roi", "phan_tram"])
