"""Train mô hình đọc ký tự trên biển số.

Chạy:
    python train_doc.py                    # tải bộ ảnh qua kagglehub rồi train
    python train_doc.py --nguon <thư mục>  # dùng bộ ảnh đã tải
    python train_doc.py --vnlp             # thêm 37 nghìn biển chụp thật của bộ VNLP
    python train_doc.py --vnlp --tu ket_qua/doc_bien/doc_bien.pt --anh-xau  # mô hình thứ hai, cho ảnh nhòe, lóa
"""

from __future__ import annotations

import argparse
import random
import shutil
from tempfile import NamedTemporaryFile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from doc_bien import SO_O, DocBien, chon_may, chuan_hoa, khoang_cach, ma_hoa, nap, thanh_tensor, them_le, ve_co_chuan
from du_lieu import doc_anh
from tim_nguon import tim_nguon

CONF_KHO = 0.7
CONF_NHAN_SAI = 0.93  # đọc chắc cỡ này mà vẫn khác nhãn thì gần như luôn là nhãn sai
BO_KAGGLE = "topkek69/vietnamese-license-plate-ocr"
BO_VNLP = "saimonv/iot-parking-plates"
SO_VAL_VNLP = 1000


def doc_bang(nguon: Path) -> pd.DataFrame:
    """Gộp hai bảng nhãn. Tên car_, mb_ là ảnh chụp thật, còn lại là biển dựng."""
    bang = []
    for tep, thu_muc in (("crop_labels.csv", "cropped"), ("gen_labels.csv", "generated")):
        goc = next(iter(nguon.rglob(tep)), None)
        if goc is None:
            raise FileNotFoundError(f"Không thấy {tep} trong {nguon}")
        b = pd.read_csv(goc, encoding="utf-8-sig", dtype=str)
        b["tep"] = [goc.parent.parent / thu_muc / t for t in b["Name"]]
        b["that"] = b["Name"].str.startswith(("car_", "mb_"))
        bang.append(b)
    b = pd.concat(bang, ignore_index=True)
    b["chu"] = b["Label"].map(chuan_hoa)
    return b[b["chu"].str.len().between(6, SO_O)].reset_index(drop=True)


def chia(b: pd.DataFrame, seed: int = 0) -> pd.Series:
    """Val và test chỉ lấy biển thật. Một biển số chỉ nằm ở một tập, kể cả bản dựng."""
    tap = pd.Series("train", index=b.index)
    rng = random.Random(seed)
    for dau in ("car_", "mb_"):
        so = sorted(set(b.loc[b["Name"].str.startswith(dau), "chu"]))
        rng.shuffle(so)
        n = len(so)
        for ten, nhom in (("val", so[: n * 15 // 100]), ("test", so[n * 15 // 100 : n * 40 // 100])):
            trung = b["chu"].isin(nhom)
            tap[trung & b["that"]] = ten
            tap[trung & ~b["that"]] = "bo"
    return tap


def doc_them(tep: Path, cam: set[str]) -> pd.DataFrame:
    """Nhãn từ gan_nhan_them.py. Bỏ biển số đã có trong val, test."""
    b = pd.read_csv(tep, dtype=str, keep_default_na=False)
    b["Name"], b["tep"] = b["tep"], [tep.parent / t for t in b["tep"]]
    b["chu"], b["that"], b["tap"] = b["chu"].map(chuan_hoa), True, "train"
    return b[b["chu"].str.len().between(6, SO_O) & ~b["chu"].isin(cam)]


def doc_vnlp(nguon: Path) -> pd.DataFrame:
    """Biển đã cắt của bộ VNLP, chia sẵn theo biển số nên không biển nào nằm ở hai tập."""
    goc = next(iter(nguon.rglob("ocr/train.csv")), None)
    if goc is None:
        raise FileNotFoundError(f"Không thấy ocr/train.csv trong {nguon}")
    b = pd.concat([pd.read_csv(goc.with_name(f"{t}.csv"), dtype=str).assign(tap=t) for t in ("train", "val", "test")], ignore_index=True)
    b["Name"], b["tep"] = "vnlp/" + b["path"], [goc.parent / t for t in b["path"]]
    b["chu"], b["that"] = b["label"].map(chuan_hoa), True
    b = b[b["chu"].str.len().between(6, SO_O)]
    val = b[b["tap"] == "val"]
    b.loc[val.index.difference(val.sample(min(SO_VAL_VNLP, len(val)), random_state=0).index), "tap"] = "bo"  # chấm mỗi epoch thì ngần này là đủ
    return b


def loa_den(anh: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Đèn pha hoặc đèn hậu hắt vào làm trắng xóa một phần biển, có khi mất hẳn vài ký tự."""
    cao, rong = anh.shape
    y, x = np.mgrid[0:cao, 0:rong].astype(np.float32)
    for _ in range(rng.integers(1, 4)):
        tx, ty = rng.uniform(-0.1, 1.1) * rong, rng.uniform(-0.1, 1.1) * cao
        t = rng.uniform(0, np.pi)
        u, v = (x - tx) * np.cos(t) + (y - ty) * np.sin(t), (y - ty) * np.cos(t) - (x - tx) * np.sin(t)
        r = cao * rng.uniform(0.08, 0.45)
        xa = (u / (r * rng.uniform(1, 3))) ** 2 + (v / r) ** 2
        anh = anh + rng.uniform(60, 280) * np.exp(-(xa ** rng.uniform(0.6, 1.5))) + rng.uniform(0, 60) * np.exp(-xa / 12)
    return np.clip(anh, 0, 255)


def nhoe(anh: np.ndarray, cao_chu: float, rng: np.random.Generator) -> np.ndarray:
    """Nhòe do xe chạy hoặc mất nét, tính theo chiều cao chữ để biển to hay nhỏ đều nhòe như nhau."""
    if rng.random() < 0.5:
        dai = cao_chu * rng.uniform(0.1, 0.65)
        n = int(dai) // 2 * 2 + 3
        # Xe chạy thì thường nhòe ngang, thỉnh thoảng nhòe dọc hoặc chéo do camera rung.
        goc = rng.normal(0, 0.3) if rng.random() < 0.6 else rng.uniform(0, np.pi)
        dx, dy = np.cos(goc) * dai / 2, np.sin(goc) * dai / 2
        nhan = np.zeros((n, n), np.float32)
        dau, cuoi = [(round((n // 2 + k * dx) * 16), round((n // 2 + k * dy) * 16)) for k in (-1, 1)]
        cv2.line(nhan, dau, cuoi, 1.0, 1, cv2.LINE_8, 4)
    else:
        r = cao_chu * rng.uniform(0.05, 0.26)
        n = int(r) * 2 + 3
        y, x = np.mgrid[:n, :n] - n // 2
        nhan = np.clip(r + 0.5 - np.hypot(x, y), 0, 1).astype(np.float32)
    sang = (anh / 255.0).astype(np.float32) ** 2.2  # cảm biến cộng ánh sáng thật, chưa qua gamma
    sang = cv2.filter2D(sang, -1, nhan / nhan.sum(), borderType=cv2.BORDER_REPLICATE)
    return (np.clip(sang, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)


def bien_doi(anh: np.ndarray, rng: np.random.Generator, xau: bool = False) -> np.ndarray:
    """Giả lập biển chụp nghiêng, cắt lệch, mờ, nhỏ, thiếu sáng, lóa đèn. xau=True thì nhòe, lóa, nhiễu nặng hơn hẳn."""
    h, w = anh.shape[:2]
    # Xoay và làm xiên bốn góc, rồi cắt theo khung chữ nhật bao ngoài như mô hình tìm biển vẫn làm.
    vuong = w < 2 * h  # biển xe máy hay bị chụp nghiêng và xiên hơn biển dài
    t = np.deg2rad(np.clip(rng.normal(0, 12 if vuong else 6), -35, 35))
    xien = rng.normal(0, 0.25 if vuong else 0.12)
    if rng.random() < (0.5 if vuong else 0.3):  # đứng lệch hẳn sang bên thì biển hẹp lại
        anh = cv2.resize(anh, (max(12, int(w * rng.uniform(0.4, 1))), h), interpolation=cv2.INTER_AREA)
        w = anh.shape[1]
    goc = np.array([[0, 0], [w, 0], [w, h], [0, h]], float) + rng.uniform(-0.05, 0.05, (4, 2)) * [w, h]
    if rng.random() < 0.3:  # cạnh ở xa máy ảnh ngắn hơn cạnh ở gần
        co_lai = rng.uniform(0, 0.12) * h
        goc[[0, 3] if rng.random() < 0.5 else [1, 2], 1] += [co_lai, -co_lai]
    goc = goc @ np.array([[1, xien], [0, 1]]) @ np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
    nho, lon = goc.min(axis=0), goc.max(axis=0)
    # Âm là cắt hụt, dương là lấy dư.
    nho, lon = nho - rng.uniform(-0.03, 0.12, 2) * (lon - nho), lon + rng.uniform(-0.03, 0.12, 2) * (lon - nho)
    ti_le = min(1.0, 240 / max(lon - nho))
    co = np.maximum(np.ceil((lon - nho) * ti_le), 12).astype(int)
    m = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [w, 0], [w, h], [0, h]]), ((goc - nho) * ti_le).astype(np.float32)
    )
    vien = cv2.BORDER_REPLICATE if rng.random() < 0.5 else cv2.BORDER_CONSTANT
    anh = cv2.warpPerspective(anh, m, co.tolist(), borderMode=vien, borderValue=int(rng.integers(0, 256)))
    if xau and rng.random() < 0.4:
        anh = nhoe(anh, h * ti_le * (0.38 if vuong else 0.7), rng)
    elif rng.random() < (0.6 if xau else 0.4):  # vừa nhòe vừa nhỏ thì chữ mất hẳn, không học được gì
        cao = int(rng.integers(10 if xau else 13, 48))
        if cao < co[1]:
            anh = cv2.resize(anh, (max(12, int(co[0] * cao / co[1])), cao), interpolation=cv2.INTER_AREA)
    if rng.random() < (0.3 if xau else 0.25):  # lóa trước khi thu nhỏ và nén, như lúc máy ảnh chụp
        anh = loa_den(anh.astype(np.float32), rng)
        k = rng.uniform(0.1, 0.75) if xau and rng.random() < 0.5 else 0  # chói cả biển, chữ bạc đi
        anh = (anh * (1 - k) + 255 * k).astype(np.uint8)
    if rng.random() < 0.3:
        anh = cv2.imdecode(cv2.imencode(".jpg", anh, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(25, 85))])[1], 0)
    anh = ve_co_chuan(anh).astype(np.float32)
    if not xau and rng.random() < 0.3:
        n = int(rng.integers(2, 5)) * 2 - 1
        nhan = np.zeros((n, n), np.float32)
        nhan[n // 2] = 1 / n
        m = cv2.getRotationMatrix2D((n // 2, n // 2), rng.uniform(0, 180), 1)
        nhan = cv2.warpAffine(nhan, m, (n, n))
        anh = cv2.filter2D(anh, -1, nhan / max(nhan.sum(), 1e-3))
    if rng.random() < 0.3:  # bóng đổ một phần biển
        x = np.linspace(-1, 1, anh.shape[1]) * rng.uniform(-1, 1) + np.linspace(-1, 1, anh.shape[0])[:, None] * rng.uniform(-1, 1)
        anh *= 1 - rng.uniform(0.2, 0.6) * (x > rng.uniform(-0.6, 0.6))
    anh = (anh - 128) * rng.uniform(0.5, 1.2) + 128 + rng.uniform(-40, 40)
    # Trời tối thì camera tăng độ nhạy nên ảnh nhiều hạt.
    anh += rng.normal(0, rng.uniform(10, 40) if xau and rng.random() < 0.12 else rng.uniform(0, 10), anh.shape)
    return np.clip(anh, 0, 255).astype(np.uint8)


def tach_chu(anh: np.ndarray, so_chu: int) -> list[tuple[int, int, int, int]] | None:
    """Khung từng ký tự (x, y, w, h) trên biển dựng sẵn, đọc từ trái sang phải, trên xuống dưới."""
    cao, rong = anh.shape
    mot_dong = rong > 3 * cao
    _, nhi_phan = cv2.threshold(anh, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if nhi_phan.mean() > 127:  # chữ tối trên nền sáng
        nhi_phan = 255 - nhi_phan
    khung = [tuple(map(int, k[:4])) for k in cv2.connectedComponentsWithStats(nhi_phan)[2][1:]]
    khung = [k for k in khung if (0.5 if mot_dong else 0.28) * cao < k[3] < 0.85 * cao and k[2] < 0.3 * rong]
    if len(khung) != so_chu:
        return None
    return sorted(khung, key=lambda k: (not mot_dong and k[1] + k[3] / 2 > cao / 2, k[0]))


class KhoChu:
    """Ký tự cắt từ biển dựng sẵn, dùng để đổi biển này thành biển khác.

    Bộ ảnh có rất ít sê-ri hai chữ cái như 29-AC và ít chữ S, U, X, Y nên cần thêm.
    """

    CHU_CAI = "ABCDEFGHKLMNPRSTUVXYZĐ"

    def __init__(self, anh: list[np.ndarray], chu: list[str]):
        self.khung = [tach_chu(a, len(c)) for a, c in zip(anh, chu)]
        self.mau: dict[str, list[np.ndarray]] = {}
        for a, c, khung in zip(anh, chu, self.khung):
            nen, muc = self._nen_va_chu(a, khung) if khung else (0, 0)
            for ky_tu, (x, y, w, h) in zip(c, khung or []):
                kho = self.mau.setdefault(ky_tu, [])
                if len(kho) < 40:
                    kho.append(np.clip((a[y : y + h, x : x + w] - nen) / (muc - nen), 0, 1).astype(np.float32))

    @staticmethod
    def _nen_va_chu(anh: np.ndarray, khung) -> tuple[float, float]:
        nen = float(np.median(anh))
        o = np.concatenate([anh[y : y + h, x : x + w].ravel() for x, y, w, h in khung]).astype(float)
        return nen, float(o[np.abs(o - nen).argmax()])

    def doi(self, i: int, anh: np.ndarray, chu: str, rng: np.random.Generator) -> tuple[np.ndarray, str]:
        khung = self.khung[i]
        if khung is None:
            return anh, chu
        nen, muc = self._nen_va_chu(anh, khung)
        cai = [c for c in self.CHU_CAI if c in self.mau]
        # 29-A1 234.56 có thể thành 29-AB 234.56.
        them_chu = len(chu) == 9 and chu[2].isalpha() and chu[3].isdigit() and rng.random() < 0.4
        moi, ra = "", anh.copy()
        for x, y, w, h in khung:
            ra[y - 1 : y + h + 1, max(0, x - 2) : x + w + 2] = nen
        for j, (c, (x, y, w, h)) in enumerate(zip(chu, khung)):
            la_chu = c.isalpha() or (them_chu and j == 3)
            m = str(rng.choice(cai if la_chu else list("123456789" if j == 0 else "0123456789")))
            o = self.mau[m][rng.integers(len(self.mau[m]))]
            rong = w
            if m == "1" != c:  # số 1 hẹp hơn hẳn các ký tự khác
                rong = w // 2
            elif c == "1" != m:
                rong = min(w + 4, o.shape[1] * h // o.shape[0])
            x = min(max(0, x + (w - rong) // 2), anh.shape[1] - rong)
            ra[y : y + h, x : x + rong] = nen + cv2.resize(o, (rong, h), interpolation=cv2.INTER_AREA) * (muc - nen)
            moi += m
        return ra, moi


class BoBien(Dataset):
    def __init__(self, b: pd.DataFrame, tang_cuong: bool, xau: bool = False):
        self.xau = xau
        self.anh = [cv2.cvtColor(doc_anh(t), cv2.COLOR_BGR2GRAY) for t in b["tep"]]
        self.chu = list(b["chu"])
        self.tang_cuong = tang_cuong
        if tang_cuong:
            dung = [t.parent.name == "generated" for t in b["tep"]]
            self.vi_tri = np.cumsum(dung) - 1
            self.dung = dung
            self.kho = KhoChu([a for a, d in zip(self.anh, dung) if d], [c for c, d in zip(self.chu, dung) if d])

    def __len__(self) -> int:
        return len(self.anh)

    def __getitem__(self, i: int):
        anh, chu = self.anh[i], self.chu[i]
        if self.tang_cuong:
            rng = np.random.default_rng(torch.randint(2**31, ()).item())
            if self.dung[i] and rng.random() < 0.8:
                anh, chu = self.kho.doi(self.vi_tri[i], anh, chu, rng)
            anh = bien_doi(anh, rng, self.xau)
        else:
            anh = them_le(anh)
        return ve_co_chuan(anh), torch.tensor(ma_hoa(chu))


def tan_suat(chu: pd.Series, that: np.ndarray) -> np.ndarray:
    """Dạng ít gặp như 29V 1910 hay 49019BD, chữ cái và mã tỉnh ít gặp được gặp nhiều hơn, còn biển thật chiếm hai phần ba mỗi epoch.

    Bộ ảnh có số biển sê-ri M gấp hơn ba lần sê-ri N, để nguyên thì mô hình hay đọc N thành M.
    Bộ VNLP thì ba phần tư là biển 36.
    """
    dang = chu.str.replace(r"\d", "0", regex=True).str.replace(r"[^0]", "A", regex=True)
    chu_cai = chu.str.extract(r"^\d\d([^\d])", expand=False).fillna("")
    trong_so = np.ones(len(chu))
    for cot in (dang, chu_cai, chu.str[:2]):
        dem = cot.groupby([that, cot]).transform("size")
        trong_so *= np.sqrt(dem.groupby(that).transform("max") / dem).clip(upper=4).to_numpy()
    for nhom, phan in ((that, 2), (~that, 1)):
        trong_so[nhom] *= phan / trong_so[nhom].sum()
    return trong_so


def gop(ds):
    return thanh_tensor([a for a, _ in ds]), torch.stack([m for _, m in ds])


def ban_kho(bo: BoBien, xau: bool, so_ban: int = 3) -> list:
    """Val chụp thật đa số dễ đọc. Thêm các bản xiên, lóa, mờ (luôn giống nhau giữa các epoch) để biết mô hình có khá lên ở biển khó."""
    rng = np.random.default_rng(0)
    return [(ve_co_chuan(bien_doi(a, rng, xau)), torch.tensor(ma_hoa(c))) for _ in range(so_ban) for a, c in zip(bo.anh, bo.chu)]


@torch.no_grad()
def dung_ca_bien(model: DocBien, bo, device: str) -> float:
    model.eval()
    dung = 0
    for x, y in DataLoader(bo, 256, collate_fn=gop):
        dung += int((model(x.to(device)).argmax(-1).cpu() == y).all(1).sum())
    return dung / len(bo)


def trung_binh(ds: list[dict], trong_so: list[float]) -> dict:
    return {k: sum(w * d[k] for w, d in zip(trong_so, ds)) if v.is_floating_point() else v for k, v in ds[0].items()}


def chep(model: DocBien) -> dict:
    return {k: v.clone() for k, v in model.state_dict().items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nguon", help=f"bỏ trống thì lấy {BO_KAGGLE} qua kagglehub")
    ap.add_argument("--vnlp", nargs="?", const="", help=f"thêm bộ VNLP, không ghi thư mục thì tải {BO_VNLP}")
    ap.add_argument("--them", type=Path, nargs="+", default=[], help="các tệp nhan.csv của gan_nhan_them.py")
    ap.add_argument("--tu", type=Path, help="train tiếp từ mô hình đã có")
    ap.add_argument("--anh-xau", action="store_true", help="train doc_bien_mo.pt, mô hình thứ hai chỉ dùng cho biển nhòe, lóa. Cần --tu")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--device", default=None)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--ra", type=Path, default=Path("ket_qua/doc_bien"))
    args = ap.parse_args()
    args.device = chon_may(args.device)
    if args.anh_xau and not args.tu:
        ap.error("--anh-xau train tiếp từ mô hình thường nên cần --tu")
    duoi = "_mo" if args.anh_xau else ""
    tep_ra = args.ra / f"doc_bien{duoi}.pt"
    if args.tu and args.tu.resolve() == tep_ra.resolve():
        with NamedTemporaryFile(dir=args.ra, prefix="doi_chung_", suffix=".pt", delete=False) as f:
            with args.tu.open("rb") as cu:
                shutil.copyfileobj(cu, f)
        args.tu = Path(f.name)
        print("Giữ mô hình đối chứng tại", args.tu)

    torch.manual_seed(0)
    b = doc_bang(tim_nguon(args.nguon, BO_KAGGLE))
    b["tap"] = chia(b)
    if args.vnlp is not None:
        b = pd.concat([b, doc_vnlp(tim_nguon(args.vnlp, BO_VNLP))], ignore_index=True)
    cam = set(b.loc[b["tap"].isin(["val", "test"]), "chu"])
    b = b[(b["tap"] != "train") | ~b["chu"].isin(cam)]  # biển số trong val, test thì không được có trong train
    b = pd.concat([b, *(doc_them(t, cam) for t in args.them)], ignore_index=True)
    args.ra.mkdir(parents=True, exist_ok=True)
    b[b["that"]][["Name", "chu", "tap"]].to_csv(args.ra / "chia_tap.csv", index=False)
    print(b.groupby(["tap", "that"]).size().to_string(), "\n")

    phan = {t: b[b["tap"] == t] for t in ("train", "val")}
    train, val = BoBien(phan["train"], True, args.anh_xau), BoBien(phan["val"], False)
    val_kho = ban_kho(val, args.anh_xau)
    trong_so = tan_suat(phan["train"]["chu"], phan["train"]["that"].to_numpy())
    if args.tu:  # biển thật mà mô hình cũ còn đọc sai hoặc chưa chắc thì cho gặp gấp ba, biển nghi sai nhãn thì bỏ
        doc = nap(args.tu, args.device).doc([them_le(a) for a, t in zip(train.anh, phan["train"]["that"]) if t])
        that = np.flatnonzero(phan["train"]["that"])
        kho = [i for i, (chu, conf) in zip(that, doc) if chu != train.chu[i] or conf < CONF_KHO]
        trong_so[kho] *= 3
        nghi = [(i, chu, conf) for i, (chu, conf) in zip(that, doc) if chu != train.chu[i] and conf >= CONF_NHAN_SAI]
        trong_so[[i for i, _, _ in nghi]] = 0
        ds = [(phan["train"]["Name"].iloc[i], train.chu[i], chu, round(conf, 3)) for i, chu, conf in nghi]
        pd.DataFrame(ds, columns=["Name", "nhan", "doc", "conf"]).to_csv(args.ra / f"nghi_sai_nhan{duoi}.csv", index=False)
        print(f"{len(kho)}/{len(that)} biển thật còn khó, trong đó bỏ {len(nghi)} biển nghi sai nhãn", flush=True)
    lay = WeightedRandomSampler(torch.from_numpy(trong_so), len(train))
    tai = DataLoader(train, args.batch, sampler=lay, num_workers=args.workers, collate_fn=gop,
                     drop_last=True, persistent_workers=args.workers > 0)

    model = (nap(args.tu, args.device, lon=args.anh_xau) if args.tu else DocBien()).to(args.device)
    for lop in (model.tron, model.tron_them)[: 1 + args.anh_xau]:
        lop.self_attn.dropout = 0  # bỏ ngẫu nhiên trên bảng attention 240x240 tốn quá nửa thời gian train bằng CPU
    lr = 1e-3 if args.tu else 2e-3
    toi_uu = torch.optim.AdamW(model.parameters(), lr, weight_decay=0.01)
    lich = torch.optim.lr_scheduler.OneCycleLR(toi_uu, lr, total_steps=args.epochs * len(tai), pct_start=0.15)
    mat_mat = nn.CrossEntropyLoss(label_smoothing=0.05)
    tot_nhat, nhat_ky, cuoi = -1.0, [], []

    moc = None

    def cham(ten: str) -> list[float]:
        """Đo trên val và val khó, hơn hẳn hoặc bằng bản tốt nhất thì lưu lại."""
        nonlocal tot_nhat
        diem = [dung_ca_bien(model, v, args.device) for v in (val, val_kho)]
        print(f"{ten}  val đúng cả biển {100 * diem[0]:.1f}%, val khó {100 * diem[1]:.1f}%", flush=True)
        if args.anh_xau:  # ảnh rõ đã có mô hình thường lo, ở đây chỉ cần đọc biển khó tốt nhất
            tot, diem_chon = True, diem[1]
        else:
            tot, diem_chon = moc is None or (diem[0] >= moc[0] and diem[1] > moc[1]), sum(diem)
        # Khi fine-tune, không đổi độ chính xác biển rõ để lấy điểm trên biển khó.
        if tot and diem_chon >= tot_nhat:
            tot_nhat = diem_chon
            with NamedTemporaryFile(dir=args.ra, suffix=".pt", delete=False) as f:
                torch.save(model.state_dict(), f)
            Path(f.name).replace(tep_ra)
        return diem

    if args.tu:  # train thêm mà không hơn thì vẫn giữ mô hình cũ
        cu = chep(model)
        moc = cham("trước khi train thêm:")
    for ep in range(1, args.epochs + 1):
        model.train()
        tong = 0.0
        for x, y in tai:
            x, y = x.to(args.device), y.to(args.device)
            loss = mat_mat(model(x).flatten(0, 1), y.flatten())
            toi_uu.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            toi_uu.step()
            lich.step()
            tong += loss.item()
        diem = cham(f"epoch {ep:3d}  loss {tong / len(tai):.3f}")
        nhat_ky.append({"epoch": ep, "loss": tong / len(tai), "val_dung_ca_bien": diem[0], "val_kho": diem[1]})
        pd.DataFrame(nhat_ky).to_csv(args.ra / f"nhat_ky{duoi}.csv", index=False)
        cuoi = [*cuoi[-2:], chep(model)]

    # Lấy trung bình trọng số của ba epoch cuối thường ổn định hơn từng epoch.
    moi = trung_binh(cuoi, [1 / len(cuoi)] * len(cuoi))
    model.load_state_dict(moi)
    cham("trung bình ba epoch cuối:")
    if args.tu:  # pha với mô hình cũ: học thêm biển mới mà không quên biển cũ
        for k in (0.25, 0.5, 0.7):
            model.load_state_dict(trung_binh([moi, cu], [k, 1-k]))
            cham(f"pha {k:.2f} mới + {1-k:.2f} cũ:")
    model = nap(tep_ra, args.device)

    test = b[b["tap"] == "test"].copy()
    doc = model.doc([them_le(doc_anh(t)) for t in test["tep"]])
    test["doc"], test["conf"] = [d[0] for d in doc], [round(d[1], 3) for d in doc]
    test["sai"] = [khoang_cach(d, c) for d, c in zip(test["doc"], test["chu"])]
    test[["Name", "chu", "doc", "conf", "sai"]].to_csv(args.ra / f"test{duoi}.csv", index=False)
    print("\nTập test (biển thật):")
    for ten, t in (("ô tô", test[test["Name"].str.startswith("car_")]), ("xe máy", test[test["Name"].str.startswith("mb_")]), ("VNLP", test[test["Name"].str.startswith("vnlp/")])):
        if t.empty:
            continue
        print(f"  {ten}: đúng cả biển {(t['sai'] == 0).sum()}/{len(t)} ({100 * (t['sai'] == 0).mean():.1f}%), CER {100 * t['sai'].sum() / t['chu'].str.len().sum():.2f}%")


if __name__ == "__main__":
    main()
