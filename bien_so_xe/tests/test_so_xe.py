import argparse
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import nhan_bien_video
import so_xe
from nhan_bien import VatThe
from nhan_bien_video import GIAY_GOP, GhiSo, TheoDoi, VetBien, ghi_duoc, xe_qua_cong
from so_xe import SoXe, con_trong_bai, ghep_luot
from test_video import bang

LUC = datetime(2026, 12, 26, 8)
ANH = np.zeros((200, 700, 3), np.uint8)


@pytest.fixture
def so(tmp_path):
    return SoXe(tmp_path / "so")


def them(so, huong, bien, phut, chac=True):
    return so.them(huong, bien, chac, "xe may", LUC + timedelta(minutes=phut))


def test_vao_roi_ra(so):
    them(so, "vao", "59X1 234.56", 0)
    them(so, "vao", "51F11111", 5)
    them(so, "ra", "59X123456", 95)
    luot = ghep_luot(so.bang())
    assert list(con_trong_bai(luot)["bien"]) == ["51F11111"]
    assert luot.loc[0, "phut"] == 95 and luot.loc[0, "ghi_chu"] == ""


def test_thieu_mot_dau(so):
    them(so, "ra", "51F11111", 0)
    them(so, "vao", "59X123456", 1)
    them(so, "vao", "59X123456", 60)
    luot = ghep_luot(so.bang())
    assert list(luot["ghi_chu"]) == ["không thấy lúc vào", "không thấy lúc ra", ""]
    assert len(con_trong_bai(luot)) == 1


def test_doc_lech_mot_ky_tu(so):
    them(so, "vao", "59X123456", 0, chac=False)
    them(so, "ra", "59X123466", 10)
    luot = ghep_luot(so.bang())
    assert len(luot) == 1 and "59X123466" in luot.loc[0, "ghi_chu"]


def test_hai_lan_deu_chac_thi_khong_ghep_lech(so):
    them(so, "vao", "59X123456", 0)
    them(so, "ra", "59X123466", 10)
    assert len(ghep_luot(so.bang())) == 2


def test_so_trong(so):
    luot = ghep_luot(so.bang())
    assert luot.empty and con_trong_bai(luot).empty


def test_nguoi_truc_sua_roi_thi_camera_khong_ghi_de(so):
    ma = them(so, "vao", "59X12345", 0, chac=False)
    so.sua(ma, "59x1-234.56")
    so.doc_lai(ma, "59X123999", True, "xe may")
    d = so.bang().iloc[0]
    assert d["bien"] == "59X123456" and d["chac"]


def test_bo_dong(so):
    so.bo(them(so, "vao", "59X123456", 0))
    assert so.bang().empty


def test_lan_truoc(so):
    them(so, "vao", "59X123456", 0)
    ma = them(so, "ra", "59X123456", 10)
    assert so.lan_truoc(ma) == ("vao", "2026-12-26 08:00:00")


def test_xoa_anh_cu(so):
    cu = so.them("vao", "59X123456", True, luc=datetime.now() - timedelta(days=40))
    moi = so.them("vao", "51F11111", True)
    for ma in (cu, moi):
        so.luu_anh(ma, ANH, ANH[:20, :50])
    so.xoa_anh_cu(30)
    con = [(so.thu_muc / d.anh).is_file() for d in so.bang().itertuples()]
    assert con == [False, True]


def bien(chu, conf=0.9, x=100.0):
    return {"hop": (x, 100.0, x + 80, 130.0), "bang": bang(chu, conf), "chu": chu, "conf_chu": conf, "chac": conf >= 0.7}


def chay(so, cac_khung, huong="vao"):
    """cac_khung: (giây, danh sách biển). Làm như chay_camera nhưng không cần mô hình."""
    td, ghi = TheoDoi(), GhiSo(so, huong)
    for giay, ds in [*cac_khung, (cac_khung[-1][0] + 60, [])]:
        for b, vet in zip(ds, td.cap_nhat(ds, giay)):
            vet.giu_anh(b, ANH, b["conf_chu"])
            if ghi_duoc(vet) and vet.ma is None:
                ghi.ghi(vet, giay)
        for vet in td.lay_xong():
            ghi.ghi(vet, giay)
    assert not td.vet and not td.xong
    return so.bang()


def test_xe_bi_che_van_la_mot_luot(so):
    b = chay(so, [(t, [bien("59X123456")]) for t in (0, 0.5, 10, 10.5)])
    assert list(b["bien"]) == ["59X123456"]
    assert (so.thu_muc / b.loc[0, "anh"]).is_file() and (so.thu_muc / b.loc[0, "anh_bien"]).is_file()


def test_luc_dau_chua_chac_sau_ro_thi_sua_dong_cu(so):
    b = chay(so, [(0, [bien("59X123455", 0.5)]), (0.5, [bien("59X123455", 0.5)]), (8, [bien("59X123456")]), (8.5, [bien("59X123456")]), (9, [bien("59X123456")])])
    assert list(b["bien"]) == ["59X123456"] and b.loc[0, "chac"]


def test_xe_dung_lau_o_cong_khong_bi_ghi_hai_lan(so):
    khung = [(t, [bien("59X123456")]) for t in range(0, 41)] + [(t, [bien("59X123456")]) for t in range(50, 53)]
    assert len(chay(so, khung)) == 1


def test_chi_kip_thay_mot_khung_thi_ghi_la_chua_chac(so):
    b = chay(so, [(0, [bien("59X123456")])])
    assert list(b["bien"]) == ["59X123456"] and not b.loc[0, "chac"]


def test_quay_lai_sau_mot_luc_la_luot_moi(so):
    khung = [(t, [bien("59X123456", x=x)]) for t, x in ((0, 100), (0.5, 300), (GIAY_GOP + 5, 100), (GIAY_GOP + 5.5, 300))]
    assert len(chay(so, khung)) == 2


def test_hai_xe_di_canh_nhau(so):
    khung = [(t, [bien("59X123456"), bien("59X123457", 0.5, x=500)]) for t in (0, 0.5, 1)]
    assert sorted(chay(so, khung)["bien"]) == ["59X123456", "59X123457"]


def test_khong_doc_duoc_van_ghi(so):
    b = chay(so, [(0, [bien("", 0.0)]), (0.5, [bien("", 0.0)])])
    assert len(b) == 1 and not b.loc[0, "chac"]


def di_qua(so, lop, ds_bien, dung_yen=False):
    td, ghi = TheoDoi(lech_max=0.5), GhiSo(so, "vao")
    for i in range(6):
        x = 0 if dung_yen else 40 * i
        vat_the = [VatThe(lop, 0.8, (x, 50, x + 150, 300))]
        ds = xe_qua_cong(vat_the, [{"hop": (x + 60, 200, x + 90, 220), "chac": False}] if i in ds_bien else [], 400)
        for d, vet in zip(ds, td.cap_nhat(ds, i * 0.3)):
            vet.loai = "xe dap"
            vet.so_bien += d["so_bien"]
            vet.giu_anh(d, ANH, d["conf_chu"])
    td.cap_nhat([], 60)
    return [ghi.ghi_khong_bien(v, 60) for v in td.lay_xong()]


def test_xe_dap_khong_bien_van_ghi(so):
    assert di_qua(so, 1, []) == [True]
    b = so.bang()
    assert b.loc[0, "loai"] == "xe dap" and b.loc[0, "bien"] == "" and not b.loc[0, "chac"]


def test_xe_co_bien_hoac_dung_yen_thi_khong_ghi_them(so):
    assert di_qua(so, 3, [2, 3]) == [False]
    assert di_qua(so, 1, [], dung_yen=True) == [False]
    assert so.bang().empty


@pytest.mark.parametrize("loai, ghi_xe", [("xe may", False), ("o to", True)])
def test_vet_xe_bi_dut_thi_khong_ghi_lai(so, loai, ghi_xe):
    """Vừa ghi một biển ở đúng chỗ xe này hiện ra: cùng loại xe thì là một xe, khác loại thì là xe đi sau."""
    ghi = GhiSo(so, "vao")
    bien_truoc = VetBien((60, 200, 90, 220), 0, 1, (60, 200, 90, 220), 3, loai, (0.9, ANH, ANH[:50, :50]))
    ghi.ghi(bien_truoc, 1)
    xe = VetBien((0, 50, 150, 300), 2, 4, (300, 50, 450, 300), 5, "xe dap", (0.9, ANH, ANH[:50, :50]))
    assert ghi.ghi_khong_bien(xe, 4) == ghi_xe


def test_bien_chi_thoang_thay_thi_van_ghi_xe(so):
    assert di_qua(so, 2, [2]) == [True]


def test_loc_xe_qua_cong():
    o_to, xe_may = VatThe(2, 0.9, (0, 0, 300, 390)), VatThe(3, 0.8, (50, 150, 150, 380))
    nho, mot_phan, mo = VatThe(1, 0.9, (0, 0, 50, 60)), VatThe(7, 0.9, (0, 10, 200, 300)), VatThe(2, 0.2, (400, 0, 700, 390))
    bien = [{"hop": (100, 300, 140, 320), "chac": True}]
    ds = xe_qua_cong([nho, mot_phan, xe_may, o_to, mo], bien, 400)
    assert [d["xe"] for d in ds] == [o_to, xe_may]
    assert all(d["so_bien"] == 2 for d in ds)


def test_chi_ghi_xe_trong_vung(so, monkeypatch, capsys):
    class CameraGia:
        def __init__(self, *_):
            pass

        def cac_khung(self):
            yield from ((i * 0.3, ANH) for i in range(4))
            yield 5.0, None
            raise KeyboardInterrupt

    cao, rong = ANH.shape[:2]
    xe = VatThe(2, 0.9, (0, 0, rong, cao))

    def may(anh):
        ds = [("51F12345", 0.1), ("60A54321", 0.6)]  # xe đậu bên trái, xe qua cổng bên phải
        return [xe], [{"hop": (x * rong, 0.5 * cao, (x + 0.1) * rong, 0.6 * cao), "bang": bang(c), "chu": c, "conf_chu": 0.95, "chac": True, "xe": xe} for c, x in ds]

    class NguonGia:
        def isOpened(self):
            return True

    monkeypatch.setattr(nhan_bien_video, "Camera", CameraGia)
    monkeypatch.setattr(nhan_bien_video, "mo_nguon", lambda nguon: NguonGia())
    nhan_bien_video.chay_camera(may, 0, "vao", so, vung=nhan_bien_video.doc_vung("0.4,0.3,1,1"))
    assert so.bang()["bien"].tolist() == ["60A54321"]
    assert "60A54321" in capsys.readouterr().out


@pytest.mark.parametrize("chu", ["0,0,1", "0.5,0,0.2,1", "0,0,2,1"])
def test_vung_sai(chu):
    with pytest.raises(argparse.ArgumentTypeError):
        nhan_bien_video.doc_vung(chu)


def test_xuat_excel_khong_bien_bien_so_thanh_so_mu(so, tmp_path, monkeypatch):
    for bien in ("30E00123", "59X112345"):
        so.them("vao", bien, True, "o to", LUC)
    monkeypatch.setattr("sys.argv", ["so_xe.py", "--so", str(so.thu_muc), "--xuat", str(tmp_path / "x.csv")])
    so_xe.main()
    assert list(pd.read_csv(tmp_path / "x.csv")["bien"]) == ["30E 00123", "59X112345"]


def test_bang_co_ly_do_can_xem_lai(so):
    so.them("vao", "51F11111", False, "o to", LUC)
    so.ghi_cong("ra", "51F22222", True, "o to", np.ones(16, np.float32) / 16, LUC)
    assert list(so.bang()["ly_do"]) == ["", "thiếu lượt vào"]


def test_sao_luu_khong_ghi_de(so, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["so_xe.py", "--so", str(so.thu_muc), "--sao-luu", str(tmp_path / "ban_sao.db")])
    so_xe.main()
    truoc = (tmp_path / "ban_sao.db").read_bytes()
    with pytest.raises(SystemExit, match="Không sao lưu được"):
        so_xe.main()
    assert (tmp_path / "ban_sao.db").read_bytes() == truoc
