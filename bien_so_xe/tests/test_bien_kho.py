import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import doc_bien as db
import train_bien_kho as train
from so_sanh_ocr import khoang_tang, thong_ke, tinh_huong


def test_chan_bien_trung_giua_cac_nguon(tmp_path, monkeypatch):
    b = pd.DataFrame({"chu": ["30A12345", "30A12346", "30A12347"], "that": [True, False, True]})
    monkeypatch.setattr(train, "doc_bang", lambda _: b)
    monkeypatch.setattr(train, "chia", lambda _: ["train", "train", "test"])
    v = pd.DataFrame({"chu": ["30A12346", "29A11111"], "tap": ["bo", "train"]})
    monkeypatch.setattr(train, "doc_vnlp", lambda _: v)
    them = tmp_path / "them.csv"
    them.write_text("tep,chu\n1.jpg,30A-123.47\n2.jpg,43A12345\n3.jpg,43A12346\n")
    giu = tmp_path / "giu.csv"
    giu.write_text("tep,chu\n4.jpg,43A12345\n")
    bang, cam = train.du_lieu(tmp_path, tmp_path, [them], True, [giu])
    assert cam == {"30A12346", "30A12347", "43A12345"}
    assert list(bang.chu) == ["30A12345", "43A12346"]


def test_do_tin_cay_va_cer():
    def bang(chu, p):
        a = np.zeros((db.SO_O, db.TRONG + 1))
        a[np.arange(db.SO_O), db.ma_hoa(chu)] = p
        return a

    ds = [bang("30A12345", .9), bang("30A12346", .9), bang("30A12345", .6), bang("30A1234A", .9)]
    d, sai = thong_ke(["30A12345"] * 4, ds)
    assert list(sai) == [0, 1, 0, 1]
    assert d == dict(n=4, dung=2, cer=2/32, chac_dung=1, chac_sai=1)
    with pytest.raises(ValueError):
        thong_ke(["30A12345"], ds)


def test_cung_anh_cung_phep_thu(tmp_path):
    rng = np.random.default_rng(42)
    a = rng.integers(0, 256, (46, 120), dtype=np.uint8)
    tep = tmp_path / "a.png"
    cv2.imwrite(str(tep), a)
    b = pd.DataFrame({"tep": [tep]})
    ds = dict(tinh_huong(b, 8))
    assert len(ds) == 9
    for kieu, anh in tinh_huong(b, 8):
        assert np.array_equal(ds[kieu][0], anh[0])
    for _ in range(30):
        assert train.anh_kho(a, rng).shape == (db.CAO, db.RONG)


def test_bootstrap_theo_bien():
    nhan = ["30A12345", "30A12345", "30A12346"]
    cu = np.array([1, 1, 0])
    moi = np.array([0, 0, 1])
    kq = khoang_tang(nhan, cu, moi)
    assert kq["so_bien"] == 2
    assert kq["tang_dpt"] == pytest.approx(100/3)
    assert kq["duoi95"] == -100 and kq["tren95"] == 100
