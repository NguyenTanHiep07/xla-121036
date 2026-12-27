import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import nhan_bien_video
from doc_bien import KY_TU, SO_O, TRONG, ma_hoa
from nhan_bien_video import GIAY_GOP, GIAY_MAT, Camera, TheoDoi


def bang(chu: str, conf: float = 0.9, mo: str = "") -> np.ndarray:
    """Bảng xác suất như mô hình đọc ra chu. Ô nào có dấu ? ở mo thì gần như không biết là chữ gì."""
    b = np.full((SO_O, TRONG + 1), (1 - conf) / TRONG)
    b[range(SO_O), ma_hoa(chu) if chu else TRONG] = conf
    for i, c in enumerate(mo):
        if c == "?":
            b[i] = 0.9 / TRONG
            b[i, KY_TU.index(chu[i])] = 0.1
    return b


def bien(x: float, chu: str, conf: float = 0.9) -> dict:
    return {"hop": (x, 100.0, x + 80, 130.0), "bang": bang(chu, conf), "chu": chu, "conf_chu": conf, "chac": conf >= 0.7}


def test_bo_phieu_qua_cac_khung():
    td = TheoDoi()
    for i, chu in enumerate(("30A12345", "30A12345", "80A12345", "30A12345")):
        td.cap_nhat([bien(100 + 10 * i, chu)], i * 0.1)
    kq = td.ket_qua()
    assert len(kq) == 1
    assert kq.loc[0, "chu"] == "30A12345" and kq.loc[0, "chac"] and kq.loc[0, "so_lan"] == 4


def test_ghep_cac_khung_mat_so_khac_nhau():
    """Không khung nào đọc trọn vẹn biển 30A12345 nhưng ghép lại thì ra, và phải báo chưa chắc."""
    td = TheoDoi()
    for i, (chu, mo) in enumerate((("80A12345", "?"), ("30A12346", "       ?"), ("30A17345", "    ?"))):
        td.cap_nhat([{**bien(100, chu, 0.1), "bang": bang(chu, mo=mo)}], i * 0.1)
    kq = td.ket_qua()
    assert kq.loc[0, "chu"] == "30A12345" and not kq.loc[0, "chac"]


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
        td.cap_nhat([], t + 0.05)
    kq = td.ket_qua()
    assert len(td.xong + td.vet) == 2 and len(kq) == 1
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
    for t, x in ((0, 100), (0.1, 200), (GIAY_GOP + 5, 100), (GIAY_GOP + 5.1, 200)):
        td.cap_nhat([bien(x, "30A12345")], t)
    assert list(td.ket_qua()["tu_giay"]) == [0, GIAY_GOP + 5]


def test_bien_khong_doc_duoc_khong_bi_gop_chung():
    td = TheoDoi()
    for i in range(3):
        td.cap_nhat([bien(100, "", 0.0), bien(900, "", 0.0)], i * 0.1)
    assert len(td.ket_qua()) == 2


def test_may_cham_van_noi_duoc_vet():
    td = TheoDoi()
    for i in range(3):
        td.cap_nhat([bien(100, "30A12345")], i * (GIAY_MAT + 0.5))
    assert len(td.vet) == 1 and td.vet[0].so_lan == 3


def test_camera_chi_lay_khung_moi_nhat():
    class Vao:
        n = 0

        def read(self):
            time.sleep(0.01)
            self.n += 1
            return True, self.n

    khung = Camera("gia", Vao()).cac_khung()
    dau = next(khung)[1]
    time.sleep(0.3)
    assert next(khung)[1] >= dau + 10


def test_mot_lan_diem_cao_chua_du_chac():
    td = TheoDoi()
    for i, conf in enumerate((0.6, 0.62, 0.75, 0.58, 0.6, 0.61)):
        td.cap_nhat([bien(100, "86BG59096", conf)], i * 0.1)
    assert not td.ket_qua().loc[0, "chac"]


def test_camera_mat_tin_hieu_thi_noi_lai(monkeypatch, capsys):
    class Vao:
        def __init__(self, khung):
            self.khung = list(khung)

        def read(self):
            time.sleep(0.05)
            return (True, self.khung.pop(0)) if self.khung else (False, None)

        def release(self):
            pass

    # Lần nối đầu vẫn chưa có hình, lần sau mới có.
    lan = iter([Vao([]), Vao(range(100, 200))])
    ngu = time.sleep
    monkeypatch.setattr(nhan_bien_video, "mo_nguon", lambda nguon: next(lan))
    monkeypatch.setattr(nhan_bien_video.time, "sleep", lambda s: ngu(min(s, 0.05)))
    khung = Camera("rtsp://gia", Vao([1])).cac_khung()
    assert next(khung)[1] == 1
    assert next(khung)[1] >= 100
    ra = capsys.readouterr().out
    assert ra.count("Mất tín hiệu") == 1 and ra.count("Đã nối lại") == 1


def test_xe_dau_bi_che_lau_van_la_mot_luot():
    td = TheoDoi()
    for t in (0, 0.1, GIAY_GOP + 30, GIAY_GOP + 30.1):
        td.cap_nhat([bien(100, "30A12345")], t)
    assert list(td.ket_qua()["so_lan"]) == [4]


@pytest.mark.parametrize("nguon", ["khong_co.mp4", "ENV"])
def test_go_sai_nguon_thi_bao_ngay(monkeypatch, nguon):
    monkeypatch.delenv("CAMERA_URL", raising=False)
    monkeypatch.setattr("sys.argv", ["nhan_bien_video.py", nguon, "--model", "a.pt", "--model-doc", "b.pt"])
    with pytest.raises(SystemExit, match="Không thấy tệp video"):
        nhan_bien_video.main()


def test_thieu_mo_hinh_thi_noi_ro_tep_nao(monkeypatch):
    monkeypatch.setattr("sys.argv", ["nhan_bien_video.py", "0", "--model", "a.pt", "--model-doc", "b.pt"])
    with pytest.raises(SystemExit, match="a.pt, b.pt"):
        nhan_bien_video.main()
