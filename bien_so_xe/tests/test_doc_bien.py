import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import doc_bien as db
import gan_nhan_them as gn
import train_doc as td


def test_ma_hoa_va_giai_ma():
    for chu in ("30F 11292", "60MĐ2 50102", "KP 4787"):
        ma = db.ma_hoa(chu)
        assert len(ma) == db.SO_O
        assert db.giai_ma(ma) == db.chuan_hoa(chu)


@pytest.mark.parametrize("chu", ["", "---", "60MĐ2 5010234"])
def test_nhan_khong_hop_le(chu):
    with pytest.raises(ValueError):
        db.ma_hoa(chu)


@pytest.mark.parametrize("chu", ["30F11292", "29V1910", "59N147102", "54L24264", "60MĐ250102", "52LD5314", "KP4787", "80123NG"])
def test_dung_dang(chu):
    assert db.dung_dang(chu)


@pytest.mark.parametrize("chu", ["", "BOE90955", "30F112", "3F11292", "30F1129A", "01A77690", "13A77690"])
def test_sai_dang(chu):
    assert not db.dung_dang(chu)


def test_doc_anh_mau_va_xam():
    model = db.DocBien()
    kq = model.doc([np.zeros((40, 60, 3), np.uint8), np.full((9, 200), 255, np.uint8)])
    assert len(kq) == 2 and all(0 <= c <= 1 for _, c in kq)
    assert model.doc([]) == []


def test_hoc_thuoc_duoc_vai_bien():
    """Vài bước train phải làm loss giảm hẳn, tránh lỗi nối sai lớp."""
    torch.manual_seed(0)
    model = db.DocBien()
    x = torch.randn(4, 1, db.CAO, db.RONG)
    y = torch.tensor([db.ma_hoa(c) for c in ("30F11292", "59N147102", "KP4787", "29V1910")])
    toi_uu = torch.optim.AdamW(model.parameters(), 1e-3)
    loss = []
    for _ in range(40):
        kq = torch.nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten())
        toi_uu.zero_grad()
        kq.backward()
        toi_uu.step()
        loss.append(kq.item())
    assert loss[-1] < loss[0] / 4


def test_mot_bien_khong_nam_o_hai_tap():
    so = [f"30A{i:05d}" for i in range(100)]
    b = pd.DataFrame({"Name": [f"car_{i}.jpg" for i in range(200)] + [f"type1_{i}.jpg" for i in range(100)], "chu": so * 3})
    b["that"] = b["Name"].str.startswith("car_")
    b["tap"] = td.chia(b)
    dung = b[b["tap"] != "bo"]
    assert (dung.groupby("chu")["tap"].nunique() == 1).all()
    assert b.loc[b["tap"].isin(["val", "test"]), "that"].all()
    assert (b["tap"] == "test").sum() == 50


def test_khoang_cach():
    assert td.khoang_cach("30F11292", "30F11292") == 0
    assert td.khoang_cach("30F1129", "30E11292") == 2


def bien_gia(chu: str) -> np.ndarray:
    anh = np.full((60, 300), 240, np.uint8)
    for i, c in enumerate(chu):
        cv2.putText(anh, c, (8 + 34 * i, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 10, 5)
    return anh


def test_doi_chu_giu_dung_dang_bien():
    chu = ["30F11292", "51K04876", "29H35189"]
    anh = [bien_gia(c) for c in chu]
    kho = td.KhoChu(anh, chu)
    assert all(kho.khung)
    rng = np.random.default_rng(0)
    for _ in range(20):
        moi, nhan = kho.doi(0, anh[0], chu[0], rng)
        assert db.DANG_BIEN.fullmatch(nhan) and nhan[2] in "FKH"
        assert moi.shape == anh[0].shape
    assert (anh[0] == bien_gia(chu[0])).all()


def test_khong_tach_duoc_thi_giu_nguyen():
    anh = np.full((60, 300), 200, np.uint8)
    kho = td.KhoChu([anh], ["30F11292"])
    assert kho.doi(0, anh, "30F11292", np.random.default_rng(0))[1] == "30F11292"


def test_bien_doi_ra_co_chuan():
    rng = np.random.default_rng(0)
    for co in ((14, 26), (60, 300), (300, 280)):
        for _ in range(30):
            for xau in (False, True):
                assert td.bien_doi(np.full(co, 128, np.uint8), rng, xau).shape == (db.CAO, db.RONG)


def test_noi_mo_hinh_nho_thanh_lon(tmp_path):
    """Mới nới ra thì đọc y như mô hình nhỏ, lưu rồi nạp lại vẫn là mô hình lớn. Tệp của mô hình khác thì báo lỗi."""
    nho = db.DocBien().eval()
    torch.save(nho.state_dict(), tmp_path / "nho.pt")
    lon = db.nap(tmp_path / "nho.pt", "cpu", lon=True)
    x = torch.randn(2, 1, db.CAO, db.RONG)
    with torch.no_grad():
        assert torch.allclose(lon(x), nho(x), atol=1e-5)
    torch.save(lon.state_dict(), tmp_path / "lon.pt")
    assert len(db.nap(tmp_path / "lon.pt", "cpu").them) == 2 and len(db.nap(tmp_path / "nho.pt", "cpu").them) == 0
    torch.save({k: v for k, v in nho.state_dict().items() if k != "vi_tri"}, tmp_path / "la.pt")
    with pytest.raises(ValueError):
        db.nap(tmp_path / "la.pt", "cpu")


def test_bien_mo_moi_doc_lai():
    class Gia:
        def __init__(self, chu, conf):
            self.bang = np.full((db.SO_O, db.TRONG + 1), (1 - conf) / db.TRONG)
            self.bang[range(db.SO_O), db.ma_hoa(chu)] = conf
            self.so_anh = 0

        def xac_suat(self, ds):
            self.so_anh += len(ds)
            return [self.bang for _ in ds]

    ds = [np.zeros((40, 60), np.uint8)] * 2
    for conf, chu, doc_lai in ((0.9, "30M12345", 0), (0.2, "30N12345", 2)):
        mo = Gia("30N12345", 0.6)
        kq = db.DocHaiBuoc(Gia("30M12345", conf), mo).xac_suat(ds)
        assert [db.chon_chu(b)[0] for b in kq] == [chu] * 2 and mo.so_anh == doc_lai


def test_nhoe_giu_co_va_do_sang():
    rng = np.random.default_rng(0)
    anh = np.zeros((40, 160), np.uint8)
    anh[:, ::8] = 255  # sọc đen trắng sắc nét thì filter2D hay ra số âm nhỏ
    with np.errstate(all="raise"):
        for _ in range(40):
            ra = td.nhoe(anh, 28, rng)
            assert ra.shape == anh.shape and ra.std() < anh.std()
        assert abs(int(td.nhoe(np.full((40, 160), 200, np.uint8), 28, rng).mean()) - 200) <= 1


def test_them_le_giu_anh_o_giua():
    anh = np.arange(100 * 200, dtype=np.uint32).reshape(100, 200).astype(np.uint8)
    ra = db.them_le(anh)
    assert ra.shape == (112, 224)
    assert (ra[6:-6, 12:-12] == anh).all()


def test_bo_phieu_gan_nhan():
    def nhom(*ds):
        return pd.DataFrame(ds, columns=["chu", "conf"])

    assert gn.bo_phieu(nhom(("30F11292", 0.95), ("30F11292", 0.7), ("80F11292", 0.6))) == "30F11292"
    assert gn.bo_phieu(nhom(("30F11292", 0.7), ("30F11292", 0.6))) == ""  # chưa đủ chắc
    assert gn.bo_phieu(nhom(("3F1129", 0.95), ("3F1129", 0.95))) == ""  # sai dạng biển


def test_nhan_them_khong_lot_vao_val_test(tmp_path):
    tep = tmp_path / "nhan.csv"
    tep.write_text("tep,chu,rong,conf\nanh/a.png,30F11292,50,0.9\nanh/b.png,51K82602,50,0.9\n", encoding="utf-8")
    b = td.doc_them(tep, {"30F11292"})
    assert list(b["chu"]) == ["51K82602"] and (b["tap"] == "train").all()
    assert b["tep"].iloc[0] == tmp_path / "anh/b.png"


def test_chon_may():
    assert db.chon_may("0") == "cuda:0"
    assert db.chon_may("cpu") == "cpu"


def test_tan_suat_lay_mau():
    chu = pd.Series(["30A12345"] * 90 + ["29A1910"] * 10 + ["30A12345"] * 400)
    that = np.arange(500) < 100
    w = td.tan_suat(chu, that)
    assert isinstance(w, np.ndarray)
    assert w[that].sum() == pytest.approx(2 / 3 * w.sum())
    assert w[95] == pytest.approx(9 * w[0])  # hiếm cả dạng biển lẫn mã tỉnh


def test_loa_den_lam_sang_len_va_khong_doi_co():
    rng = np.random.default_rng(0)
    anh = np.full((60, 90), 80, np.float32)
    for _ in range(20):
        ra = td.loa_den(anh, rng)
        assert ra.shape == anh.shape and (ra >= anh - 1e-3).all() and ra.max() <= 255
    assert (anh == 80).all()


def test_doc_vnlp(tmp_path):
    (tmp_path / "ocr").mkdir()
    for ten, nhan in (("train", ["36A12345", "xx"]), ("val", ["29A11111"]), ("test", ["30E-222.22"])):
        pd.DataFrame({"path": [f"crops/{ten}{i}.jpg" for i in range(len(nhan))], "label": nhan}).to_csv(tmp_path / "ocr" / f"{ten}.csv", index=False)
    b = td.doc_vnlp(tmp_path)
    assert list(b["chu"]) == ["36A12345", "29A11111", "30E22222"] and list(b["tap"]) == ["train", "val", "test"]
    assert b["tep"].iloc[0] == tmp_path / "ocr" / "crops/train0.jpg"
