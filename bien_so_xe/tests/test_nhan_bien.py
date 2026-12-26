import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import nhan_bien as nb

O_TO = nb.VatThe(2, 0.9, (100, 100, 500, 400))
BIEN = (250, 320, 350, 350)


def test_bien_tren_xe():
    assert nb.xe_mang_bien(BIEN, [O_TO]) == (O_TO, "")


def test_khong_co_xe_thi_loai():
    assert nb.xe_mang_bien(BIEN, [])[0] is None
    ghe = nb.VatThe(56, 0.9, (200, 250, 400, 450))
    assert nb.xe_mang_bien(BIEN, [ghe]) == (None, "khong nam tren xe")


def test_xe_o_cho_khac_thi_loai():
    assert nb.xe_mang_bien((700, 320, 800, 350), [O_TO])[0] is None


def test_ghe_dung_truoc_xe_thi_loai():
    ghe = nb.VatThe(56, 0.6, (200, 250, 400, 450))
    assert nb.xe_mang_bien(BIEN, [O_TO, ghe]) == (None, "nam tren ghe")


def test_ban_lon_phia_sau_xe_khong_anh_huong():
    ban = nb.VatThe(60, 0.6, (0, 0, 900, 700))
    assert nb.xe_mang_bien(BIEN, [O_TO, ban])[0] is O_TO


def test_tam_bien_bi_doan_thanh_xe():
    gia = nb.VatThe(7, 0.8, (245, 315, 355, 355))
    assert nb.xe_mang_bien(BIEN, [gia])[0] is None


def test_xe_diem_thap_khong_tinh():
    assert nb.xe_mang_bien(BIEN, [nb.VatThe(2, 0.1, O_TO.hop)])[0] is None


def test_chon_xe_nho_nhat():
    xe_may = nb.VatThe(3, 0.5, (220, 200, 380, 400))
    assert nb.xe_mang_bien(BIEN, [O_TO, xe_may])[0] is xe_may


def test_khong_co_xe_thi_khong_quet_bien(monkeypatch):
    may = object.__new__(nb.NhanBien)
    monkeypatch.setattr(may, "tim_vat_the", lambda anh: [nb.VatThe(56, 0.9, (0, 0, 50, 50))], raising=False)
    monkeypatch.setattr(may, "tim_bien", lambda anh: 1 / 0, raising=False)
    assert may(np.zeros((60, 60, 3), np.uint8))[1] == []
