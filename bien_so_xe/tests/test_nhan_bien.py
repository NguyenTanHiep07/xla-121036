import io
import random
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import nhan_bien as nb
import tao_anh_ngoai_xe as tao
import train_nen as tn
from du_lieu import doc_anh, ghi_anh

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


def test_bo_trung_giu_hop_chac_hon():
    ds = [((0, 0, 100, 100), 0.4, 7), ((2, 0, 100, 100), 0.9, 2), ((200, 0, 300, 100), 0.3, 2)]
    assert [d[1] for d in nb.bo_trung(ds, 0.8)] == [0.9, 0.3]


def test_cat_nen_che_bien_va_giu_nen():
    anh = np.full((400, 600, 3), 50, np.uint8)
    anh[180:220, 260:340] = 255  # biển trắng
    for hop in ((260, 180, 340, 220), (0, 0, 80, 40), (560, 380, 600, 400)):
        assert nb.cat_nen(anh, hop).shape == (nb.CO_NEN, nb.CO_NEN, 3)
    o = nb.cat_nen(anh, (260, 180, 340, 220))
    assert o.max() < 130  # không còn thấy biển trắng
    assert (o[5, 5] == 50).all()


def test_cat_nen_thu_nho_manh_van_dung_cho():
    anh = np.full((3000, 4000, 3), 50, np.uint8)
    anh[1000:1400, 1500:2300] = 255
    assert nb.cat_nen(anh, (1500, 1000, 2300, 1400)).max() < 130


def test_doc_ghi_anh_duong_dan_co_dau(tmp_path):
    tep = tmp_path / "ảnh xe máy.png"
    anh = np.random.default_rng(0).integers(0, 255, (20, 30, 3), np.uint8)
    ghi_anh(tep, anh)
    assert (doc_anh(tep) == anh).all()
    (tmp_path / "hỏng.jpg").write_bytes(b"abc")
    (tmp_path / "rỗng.jpg").write_bytes(b"")
    assert doc_anh(tmp_path / "hỏng.jpg") is None
    assert doc_anh(tmp_path / "rỗng.jpg") is None
    assert doc_anh(tmp_path / "không có.jpg") is None


def test_ve_moi_truong_hop():
    anh = np.zeros((200, 300, 3), np.uint8)
    xe = nb.VatThe(2, 0.9, (10, 10, 290, 190))
    chung = {"hop": (100, 100, 160, 120), "ly_do": "", "chac": False}
    for b in ({**chung, "xe": xe, "chu": "60MĐ12345"}, {**chung, "xe": xe, "chu": ""}, {**chung, "xe": None, "ly_do": "nam tren ghe", "chu": ""}):
        assert nb.ve(anh, [xe], [b]).any()


def test_tai_thieu_thi_bao_loi(tmp_path, monkeypatch):
    class Gia(io.BytesIO):
        headers = {"Content-Length": "10"}

    monkeypatch.setattr(tao.time, "sleep", lambda _: None)
    monkeypatch.setattr(tao.urllib.request, "urlopen", lambda *a, **k: Gia(b"abc"))
    with pytest.raises(OSError):
        tao.tai("http://x/a.jpg", tmp_path / "a.jpg")
    assert not (tmp_path / "a.jpg").exists()
    monkeypatch.setattr(tao.urllib.request, "urlopen", lambda *a, **k: Gia(b"0123456789"))
    assert tao.tai("http://x/a.jpg", tmp_path / "a.jpg").read_bytes() == b"0123456789"


def test_xe_mo_nhat_phai_co_nen_giong_xe(monkeypatch):
    may = object.__new__(nb.NhanBien)
    may.nen, may.xe = object(), None
    monkeypatch.setattr(may, "_chay", lambda *a, **k: np.empty((0, 6)), raising=False)
    yeu = nb.VatThe(3, 0.08, O_TO.hop)
    anh = np.zeros((600, 700, 3), np.uint8)
    for diem, nhan in ((0.95, True), (0.6, False)):
        monkeypatch.setattr(may, "nen_la_xe", lambda *a, diem=diem: diem, raising=False)
        assert (may.xet(anh, BIEN, [yeu])[0] is yeu) == nhan
        assert may.xet(anh, BIEN, [O_TO])[0] is O_TO
        assert may.xet(anh, BIEN, [])[0] is None
    may.nen = None
    assert may.xet(anh, BIEN, [yeu])[0] is None


def test_dan_bia_chi_doi_quanh_bien():
    rng = random.Random(0)
    anh, nguon = np.zeros((200, 300, 3), np.uint8), np.full((120, 160, 3), 200, np.uint8)
    for _ in range(50):
        x, y = rng.uniform(20, 280), rng.uniform(20, 180)
        bien = (x - 15, y - 10, x + 15, y + 10)
        ra = tn.dan_bia(anh, bien, nguon, rng)
        ys, xs = np.nonzero(ra[..., 0])
        assert ra.shape == anh.shape and not anh.any()
        assert ra[int(y), int(x), 0] == 200
        # Chỉ che một vùng quanh biển, không phủ hết xe.
        assert np.ptp(xs) <= 30 * 5.2 and np.ptp(ys) <= 30 * 5.2


def test_bien_tren_xe_dap_chi_nhan_khi_nen_rat_giong_xe(monkeypatch):
    may = object.__new__(nb.NhanBien)
    monkeypatch.setattr(may, "xe", None, raising=False)
    monkeypatch.setattr(may, "nen", object(), raising=False)
    monkeypatch.setattr(may, "_chay", lambda *a, **k: [], raising=False)
    xe_dap = nb.VatThe(1, 0.9, O_TO.hop)
    anh = np.zeros((480, 640, 3), np.uint8)
    for diem, nhan in ((0.95, True), (0.6, False)):
        monkeypatch.setattr(may, "nen_la_xe", lambda *a, d=diem: d, raising=False)
        assert (may.xet(anh, BIEN, [xe_dap])[0] is xe_dap) == nhan


def test_ten_loai_xe():
    xe_dap, xe_may = nb.VatThe(1, 0.9, O_TO.hop), nb.VatThe(3, 0.9, O_TO.hop)
    assert nb.ten_loai(xe_dap) == "xe dap"
    assert nb.ten_loai(xe_dap, {"chu": "59X123456"}) == "xe may"
    assert nb.ten_loai(xe_may, {"chu": "29MĐ112345"}) == "xe may dien"
