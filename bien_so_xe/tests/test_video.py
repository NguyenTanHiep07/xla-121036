import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nhan_bien_video import GIAY_GOP, GIAY_MAT, TheoDoi


def bien(x: float, chu: str, conf: float = 0.9) -> dict:
    return {"hop": (x, 100.0, x + 80, 130.0), "chu": chu, "conf_chu": conf, "chac": conf >= 0.7}


def test_bo_phieu_qua_cac_khung():
    td = TheoDoi()
    for i, chu in enumerate(("30A12345", "30A12345", "80A12345", "30A12345")):
        td.cap_nhat([bien(100 + 10 * i, chu)], i * 0.1)
    kq = td.ket_qua()
    assert len(kq) == 1
    assert kq.loc[0, "chu"] == "30A12345" and kq.loc[0, "chac"] and kq.loc[0, "so_lan"] == 4


def test_hai_xe_canh_nhau_khong_lan_vet():
    td = TheoDoi()
    for i in range(3):
        td.cap_nhat([bien(300 - 20 * i, "51K82602"), bien(100 + 20 * i, "29D274354")], i * 0.1)
    assert sorted(td.ket_qua()["chu"]) == ["29D274354", "51K82602"]
    assert len(td.vet) == 2


def test_bao_nham_mot_khung_thi_bo():
    td = TheoDoi()
    td.cap_nhat([bien(100, "30A12345")], 0)
    assert td.ket_qua().empty


def test_mat_dau_roi_thay_lai_thi_gop():
    td = TheoDoi()
    for t in (0, 0.1, GIAY_MAT + 2, GIAY_MAT + 2.1):
        td.cap_nhat([bien(100, "30A12345")], t)
    kq = td.ket_qua()
    assert len(td.vet) == 2 and len(kq) == 1
    assert kq.loc[0, "tu_giay"] == 0 and kq.loc[0, "den_giay"] == pytest.approx(GIAY_MAT + 2.1)


def test_doc_khong_dong_nhat_thi_khong_chac():
    td = TheoDoi()
    for i, chu in enumerate(("30A12345", "80A12345", "36A12345")):
        td.cap_nhat([bien(100, chu)], i * 0.1)
    assert not td.ket_qua().loc[0, "chac"]


def test_xe_khac_vao_dung_cho_cu_thi_tach():
    td = TheoDoi()
    for i, chu in enumerate(["51L55255"] * 3 + ["29H68397"] * 3):
        td.cap_nhat([bien(100, chu)], i * 0.1)
    assert sorted(td.ket_qua()["chu"]) == ["29H68397", "51L55255"]


def test_xe_vao_roi_ra_la_hai_luot():
    td = TheoDoi()
    for t in (0, 0.1, GIAY_GOP + 5, GIAY_GOP + 5.1):
        td.cap_nhat([bien(100, "30A12345")], t)
    assert list(td.ket_qua()["tu_giay"]) == [0, GIAY_GOP + 5]


def test_bien_khong_doc_duoc_khong_bi_gop_chung():
    td = TheoDoi()
    for i in range(3):
        td.cap_nhat([bien(100, "", 0.0), bien(900, "", 0.0)], i * 0.1)
    assert len(td.ket_qua()) == 2
