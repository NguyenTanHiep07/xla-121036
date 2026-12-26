import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import du_lieu as dl


def tao_anh(tep: Path, seed: int, nhieu: int = 0) -> None:
    """Ảnh nhiễu mảng lớn, nhieu > 0 thì lệch chút ít như ảnh nén lại."""
    tep.parent.mkdir(parents=True, exist_ok=True)
    nen = np.random.default_rng(seed).integers(0, 256, (12, 16, 3), dtype=np.uint8)
    anh = np.asarray(Image.fromarray(nen).resize((320, 240), Image.Resampling.BICUBIC)).astype(int)
    if nhieu:
        anh = anh + np.random.default_rng(seed + 1000).integers(-nhieu, nhieu + 1, anh.shape)
    Image.fromarray(np.clip(anh, 0, 255).astype(np.uint8)).save(tep)


@pytest.fixture
def bo_anh(tmp_path: Path) -> Path:
    nguon = tmp_path / "goc" / "splits"
    for i in range(60):
        tap = "train" if i < 40 else "valid" if i < 50 else "test"
        tep = nguon / tap / "images" / f"{i}_jpg.rf.abc{i}.jpg"
        tao_anh(tep, i)
        nhan = nguon / tap / "labels" / f"{tep.stem}.txt"
        nhan.parent.mkdir(parents=True, exist_ok=True)
        # Ảnh 320x240: hộp 0.3x0.1 là biển dài (4,0), hộp 0.2x0.2 là biển vuông (1,33)
        nhan.write_text("0 0.5 0.5 0.3 0.1\n" if i % 3 == 0 else "0 0.5 0.5 0.2 0.2\n")
    return nguon


def them(nguon: Path, tap: str, ten: str, seed: int, nhan: str | None, nhieu: int = 0) -> None:
    tao_anh(nguon / tap / "images" / f"{ten}.jpg", seed, nhieu)
    if nhan is not None:
        (nguon / tap / "labels" / f"{ten}.txt").write_text(nhan)


def test_doc_nhan_hop_va_da_giac():
    hop, loi = dl.doc_nhan("0 0.5 0.5 0.2 0.1\n0 0.1 0.1 0.3 0.1 0.3 0.2 0.1 0.2\n\n")
    assert loi == []
    assert np.allclose(hop, [(0.5, 0.5, 0.2, 0.1), (0.2, 0.15, 0.2, 0.1)])


@pytest.mark.parametrize(
    "dong", ["a 0.5 0.5 0.1 0.1", "0 0.5 0.5 0.1", "1 0.5 0.5 0.1 0.1", "0 0.5 0.5 0 0.1", "0 nan 0.5 0.1 0.1", "0"]
)
def test_doc_nhan_bo_dong_hong(dong):
    hop, loi = dl.doc_nhan(dong)
    assert hop == [] and len(loi) == 1


def test_doc_nhan_cat_mep_va_bo_hop_lap():
    hop, loi = dl.doc_nhan("0 0.95 0.5 0.2 0.1\n0 0.95 0.5 0.2 0.1")
    assert np.allclose(hop, [(0.925, 0.5, 0.15, 0.1)])
    assert sum("lặp" in x for x in loi) == 1


def test_loai_bien():
    assert dl.la_bien_dai((0, 0, 520, 110), 1, 1)
    assert not dl.la_bien_dai((0, 0, 330, 165), 1, 1)
    assert not dl.la_bien_dai((0, 0, 190, 140), 1, 1)


def test_ten_goc():
    assert dl.ten_anh_goc("106_jpg.rf.ZpYCA7jEO6oaIB1wYYJ0.jpg") == "106_jpg"
    assert dl.ten_anh_goc("xe.may.jpg") == "xe.may"


def test_thieu_nhan_khac_nhan_rong(bo_anh):
    them(bo_anh, "train", "rong", 200, "")
    them(bo_anh, "train", "thieu", 201, None)
    (bo_anh / "train/images/hong.jpg").write_bytes(b"khong phai anh")
    theo_ten = {a.duong_dan.stem: a for a in dl.doc_bo_anh(bo_anh)}
    assert theo_ten["rong"].dung_duoc and theo_ten["rong"].loai == "khong_bien"
    assert not theo_ten["thieu"].dung_duoc
    assert not theo_ten["hong"].dung_duoc


def test_nhom_khong_nam_o_hai_tap(bo_anh):
    # Một bản tăng cường cùng tên gốc và một ảnh trùng khác tên, đều ở tập khác.
    them(bo_anh, "test", "0_jpg.rf.zzz", 300, "0 0.5 0.5 0.3 0.1")
    them(bo_anh, "test", "ten_khac", 5, "0 0.5 0.5 0.2 0.2", nhieu=6)
    ds = dl.doc_bo_anh(bo_anh)
    assert dl.gom_nhom(ds) == 60
    assert dl.ro_ri_tap_goc(ds) == 2
    dl.chia_tap(ds)
    tap: dict[int, set[str]] = {}
    for a in ds:
        if a.tap:
            tap.setdefault(a.nhom, set()).add(a.tap)
    assert all(len(t) == 1 for t in tap.values())
    for t in ("val", "test"):
        ten = [a.ten_goc for a in ds if a.tap == t]
        assert len(ten) == len(set(ten))


def test_ban_tang_cuong_chi_o_train(bo_anh):
    for i in range(20):
        them(bo_anh, "train", f"{i}_jpg.rf.ban2", 400 + i, "0 0.5 0.5 0.2 0.2")
    ds = dl.doc_bo_anh(bo_anh)
    dl.gom_nhom(ds)
    dl.chia_tap(ds)
    assert {a.tap for a in ds if a.duong_dan.stem.endswith("ban2")} == {"train"}
    assert all(a.tap for a in ds)


def test_anh_nao_cung_tang_cuong_thi_van_co_test(bo_anh):
    for i in range(60):
        them(bo_anh, "train", f"{i}_jpg.rf.ban2", 400 + i, "0 0.5 0.5 0.2 0.2")
    ds = dl.doc_bo_anh(bo_anh)
    dl.gom_nhom(ds)
    dl.chia_tap(ds)
    train, val, test = dl.bang_thong_ke(ds)["so_anh"]
    assert train == 84 and val + test == 18 and min(val, test) >= 8


def test_ti_le_va_lap_lai_duoc(bo_anh):
    lan = []
    for _ in range(2):
        ds = dl.doc_bo_anh(bo_anh)
        dl.gom_nhom(ds)
        dl.chia_tap(ds)
        lan.append([a.tap for a in ds])
    assert lan[0] == lan[1]
    bang = dl.bang_thong_ke(ds).set_index("tap")
    assert bang["so_anh"].tolist() == [42, 9, 9]
    assert bang["bien_dai"].tolist() == [14, 3, 3]


def test_ghi_va_chay_lai(bo_anh, tmp_path):
    ds = dl.doc_bo_anh(bo_anh)
    dl.gom_nhom(ds)
    dl.chia_tap(ds)
    ra = tmp_path / "chia"
    for _ in range(2):
        dl.ghi_bo_chia(ds, ra)
    anh = sorted(p.stem for p in ra.glob("images/*/*"))
    nhan = sorted(p.stem for p in ra.glob("labels/*/*.txt"))
    assert anh == nhan and len(anh) == 60
    assert len(list(bo_anh.rglob("*.jpg"))) == 60  # ghi lại không đụng ảnh gốc


def test_khong_xoa_thu_muc_la(bo_anh, tmp_path):
    (tmp_path / "giu.txt").write_text("x")
    with pytest.raises(FileExistsError):
        dl.ghi_bo_chia([], tmp_path)
    assert (tmp_path / "giu.txt").exists()


def test_anh_them_chia_theo_bang(bo_anh, tmp_path):
    bang = tmp_path / "chia.csv"
    bang.write_text("anh,tap\n3_jpg,val\n4_jpg,bai_xe\n")
    ds = dl.doc_bo_anh(bo_anh, dl.SO_LOP_THEM)
    dl.chia_them(ds, bang)
    assert {a.ten_goc: a.tap for a in ds if a.tap != "train"} == {"3_jpg": "val", "4_jpg": "bai_xe"}
    yaml = dl.ghi_bo_chia(ds, tmp_path / "ra", chep=True)
    assert len(list((yaml.parent / "images" / "bai_xe").iterdir())) == 1
    assert "images/bai_xe" in (yaml.parent / "bai_xe.yaml").read_text()


def test_khong_tao_duoc_lien_ket_thi_chep(bo_anh, tmp_path, monkeypatch):
    ds = dl.doc_bo_anh(bo_anh)
    dl.gom_nhom(ds)
    dl.chia_tap(ds)
    monkeypatch.setattr(Path, "symlink_to", lambda *a, **k: (_ for _ in ()).throw(OSError("cần quyền quản trị")))
    yaml = dl.ghi_bo_chia(ds, tmp_path / "ra")
    anh = [p for p in (yaml.parent / "images").rglob("*.jpg")]
    assert len(anh) == 60 and not any(p.is_symlink() for p in anh)
