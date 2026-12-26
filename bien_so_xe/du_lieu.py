"""Đọc bộ ảnh biển số nhãn YOLO, kiểm tra nhãn và chia lại train/val/test.

Chạy:
    python du_lieu.py            # tải bộ ảnh qua kagglehub
    python du_lieu.py --them     # thêm hai bộ có nhiều ảnh camera bãi xe
"""

from __future__ import annotations

import argparse
import os
import random
import re
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from tim_nguon import tim_nguon

BO_KAGGLE = "tanhphp/vietnamese-license-plates"
BO_THEM = ("duydieunguyen/licenseplates", "bomaich/vnlicenseplate")
SO_LOP_THEM = 2  # bộ đầu tách biển dài và biển vuông thành hai lớp, ở đây gộp làm một
# Ảnh nào của hai bộ trên để riêng cho val và bai_xe (tập đo ở bãi xe). Chia theo biển số đọc được,
# vì cùng một xe vào ra nhiều lần thì ảnh khác nhau, dHash không nhận ra.
CHIA_THEM = Path(__file__).with_name("chia_bai_xe.csv")
DUOI_ANH = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TAP = ("train", "val", "test")
BAI_XE = "bai_xe"

# Biển dài ô tô 520x110 mm có tỉ lệ 4,7. Biển ngắn 330x165 là 2,0 và biển xe máy
# 190x140 là 1,4. Lấy mốc 3,0 nằm giữa hai nhóm.
NGUONG_BIEN_DAI = 3.0

CANH_HASH = 16
# Hai ảnh khác nhau không quá 20/256 bit thì coi là cùng một ảnh gốc.
NGUONG_HASH = 20


def doc_anh(tep: Path) -> np.ndarray | None:
    """Như cv2.imread, nhưng đọc được cả đường dẫn có dấu tiếng Việt trên Windows."""
    try:
        return cv2.imdecode(np.fromfile(tep, np.uint8), cv2.IMREAD_COLOR)
    except (OSError, cv2.error):
        return None


def ghi_anh(tep: Path, anh: np.ndarray) -> None:
    cv2.imencode(tep.suffix, anh)[1].tofile(tep)


@dataclass
class Anh:
    duong_dan: Path
    tap_goc: str
    ten_goc: str
    rong: int = 0
    cao: int = 0
    hop: list[tuple[float, float, float, float]] = field(default_factory=list)
    loi: list[str] = field(default_factory=list)
    dung_duoc: bool = True
    hash: np.ndarray | None = None
    nhom: int = -1
    tap: str = ""

    @property
    def loai(self) -> str:
        """Loại biển có trong ảnh, dùng để chia đều các tập."""
        if not self.hop:
            return "khong_bien"
        dai = [la_bien_dai(h, self.rong, self.cao) for h in self.hop]
        if all(dai):
            return "bien_dai"
        return "lan_lon" if any(dai) else "bien_vuong"


def la_bien_dai(hop: tuple[float, float, float, float], rong: int, cao: int) -> bool:
    return (hop[2] * rong) / (hop[3] * cao) >= NGUONG_BIEN_DAI


def ten_anh_goc(ten: str) -> str:
    """Roboflow đặt tên bản tăng cường là <tên gốc>.rf.<mã>.jpg, bỏ phần mã đi."""
    return re.sub(r"\.rf\.[^.]+$", "", Path(ten).stem)


def tim_thu_muc_nhan(anh: Path) -> Path | None:
    """images/a.jpg đi với labels/a.txt, đổi thư mục images gần ảnh nhất."""
    phan = list(anh.parts)
    for i in range(len(phan) - 2, -1, -1):
        if phan[i] == "images":
            phan[i] = "labels"
            return Path(*phan).with_suffix(".txt")
    return None


def doc_nhan(noi_dung: str, so_lop: int = 1) -> tuple[list[tuple[float, float, float, float]], list[str]]:
    """Trả về các hộp (tâm x, tâm y, rộng, cao) hợp lệ và danh sách lỗi."""
    hop, loi = [], []
    for so_dong, dong in enumerate(noi_dung.splitlines(), 1):
        if not dong.strip():
            continue
        try:
            lop, *so = (float(x) for x in dong.split())
        except ValueError:
            loi.append(f"dòng {so_dong}: không phải số")
            continue
        if not np.isfinite([lop, *so]).all():
            loi.append(f"dòng {so_dong}: có NaN hoặc Inf")
            continue
        if lop != int(lop) or not 0 <= lop < so_lop:
            loi.append(f"dòng {so_dong}: lớp {lop:g} không phải biển số")
            continue
        if len(so) == 4:
            x, y, w, h = so
            x1, y1, x2, y2 = x - w / 2, y - h / 2, x + w / 2, y + h / 2
        elif len(so) >= 6 and len(so) % 2 == 0:  # nhãn đa giác, lấy hộp bao
            x1, y1, x2, y2 = min(so[::2]), min(so[1::2]), max(so[::2]), max(so[1::2])
        else:
            loi.append(f"dòng {so_dong}: có {len(so) + 1} cột")
            continue
        if min(x1, y1) < -0.01 or max(x2, y2) > 1.01:
            loi.append(f"dòng {so_dong}: hộp vượt mép ảnh, đã cắt lại")
        x1, y1, x2, y2 = (min(max(v, 0.0), 1.0) for v in (x1, y1, x2, y2))
        if x2 - x1 <= 0 or y2 - y1 <= 0:
            loi.append(f"dòng {so_dong}: hộp không có diện tích")
            continue
        moi = ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)
        if any(np.allclose(moi, cu, atol=1e-3) for cu in hop):
            loi.append(f"dòng {so_dong}: hộp lặp lại")
            continue
        hop.append(moi)
    return hop, loi


def dhash(anh: Image.Image) -> np.ndarray:
    nho = np.asarray(anh.convert("L").resize((CANH_HASH + 1, CANH_HASH), Image.Resampling.BILINEAR), dtype=np.int16)
    return (nho[:, 1:] > nho[:, :-1]).ravel()


def _doc_mot_anh(duong_dan: Path, nguon: Path, so_lop: int) -> Anh:
    ten_tap = next((p for p in duong_dan.relative_to(nguon).parts if p in ("train", "valid", "val", "test")), "?")
    a = Anh(duong_dan, "val" if ten_tap == "valid" else ten_tap, ten_anh_goc(duong_dan.name))
    try:
        with Image.open(duong_dan) as f:
            anh = ImageOps.exif_transpose(f)
            a.rong, a.cao = anh.size
            a.hash = dhash(anh)
    except (OSError, SyntaxError, ValueError) as e:
        a.loi.append(f"không mở được ảnh ({type(e).__name__})")
        a.dung_duoc = False
        return a

    tep_nhan = tim_thu_muc_nhan(duong_dan)
    if tep_nhan is None or not tep_nhan.exists():
        # Khác với tệp nhãn rỗng: rỗng nghĩa là ảnh không có biển, thiếu tệp là chưa gán.
        a.loi.append("thiếu tệp nhãn")
        a.dung_duoc = False
        return a
    noi_dung = tep_nhan.read_text(encoding="utf-8", errors="replace")
    a.hop, a.loi = doc_nhan(noi_dung, so_lop)
    if noi_dung.strip() and not a.hop:
        a.dung_duoc = False
    return a


def doc_bo_anh(nguon: Path, so_lop: int = 1) -> list[Anh]:
    tep = sorted(p for p in nguon.rglob("*") if p.suffix.lower() in DUOI_ANH and "images" in p.parts)
    if not tep:
        raise FileNotFoundError(f"Không thấy ảnh nào trong thư mục images/ dưới {nguon}")
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        return list(pool.map(lambda p: _doc_mot_anh(p, nguon, so_lop), tep))


def gom_nhom(ds: list[Anh], nguong: int = NGUONG_HASH) -> int:
    """Gom ảnh cùng tên gốc hoặc gần giống nhau vào một nhóm. Trả về số nhóm."""
    cha = list(range(len(ds)))

    def goc(i: int) -> int:
        while cha[i] != i:
            cha[i] = cha[cha[i]]
            i = cha[i]
        return i

    theo_ten: dict[str, int] = {}
    for i, a in enumerate(ds):
        cha[goc(i)] = goc(theo_ten.setdefault(a.ten_goc, i))

    # Đổi bit sang -1/+1 thì tích vô hướng = 256 - 2 * số bit khác nhau.
    bit = np.stack([a.hash for a in ds]).astype(np.float32) * 2 - 1
    for dau in range(0, len(ds), 1000):
        khac = (bit.shape[1] - bit[dau : dau + 1000] @ bit.T) / 2
        for i, j in np.argwhere(khac <= nguong):
            if dau + i < j:
                cha[goc(dau + int(i))] = goc(int(j))

    ma: dict[int, int] = {}
    for i, a in enumerate(ds):
        a.nhom = ma.setdefault(goc(i), len(ma))
    return len(ma)


def chia_them(ds: list[Anh], tep: Path = CHIA_THEM) -> None:
    tap = dict(pd.read_csv(tep, dtype=str).itertuples(index=False))
    for a in ds:
        a.tap = tap.get(a.ten_goc, "train")


def so_anh_goc(nhom: list[Anh]) -> int:
    return len({a.ten_goc for a in nhom})


def co_ban_tang_cuong(nhom: list[Anh]) -> bool:
    return len(nhom) > so_anh_goc(nhom)


def chia_tap(ds: list[Anh], ti_le: tuple[float, float, float] = (0.7, 0.15, 0.15), seed: int = 0) -> None:
    """Chia theo nhóm, mỗi loại biển chia riêng để ba tập có thành phần gần nhau."""
    nhom: dict[int, list[Anh]] = {}
    for a in ds:
        nhom.setdefault(a.nhom, []).append(a)
    theo_loai: dict[str, list[list[Anh]]] = {}
    for thanh_vien in nhom.values():
        loai = Counter(a.loai for a in thanh_vien).most_common(1)[0][0]
        theo_loai.setdefault(loai, []).append(thanh_vien)

    # Ảnh có bản tăng cường (xoay, đổi màu, làm mờ) đưa hết vào train để val và test
    # chỉ gồm ảnh chụp thật. Nếu ảnh nào cũng có bản tăng cường thì đành chia như thường.
    con_anh_sach = sum(not co_ban_tang_cuong(n) for n in nhom.values()) >= (ti_le[1] + ti_le[2]) / 2 * len(nhom)

    rng = random.Random(seed)
    for loai in sorted(theo_loai):
        cac_nhom = theo_loai[loai]
        rng.shuffle(cac_nhom)
        # Tỉ lệ tính theo số ảnh gốc, không tính số bản tăng cường.
        cac_nhom.sort(key=co_ban_tang_cuong, reverse=True)
        tong = sum(so_anh_goc(n) for n in cac_nhom)
        dem = dict.fromkeys(TAP, 0)
        for thanh_vien in cac_nhom:
            tap = max(TAP, key=lambda t: ti_le[TAP.index(t)] * tong - dem[t])
            if con_anh_sach and co_ban_tang_cuong(thanh_vien):
                tap = "train"
            dem[tap] += so_anh_goc(thanh_vien)
            for a in thanh_vien:
                a.tap = tap

    # Val và test chỉ giữ một bản cho mỗi ảnh gốc.
    da_co = set()
    for a in ds:
        if a.tap != "train":
            if a.ten_goc in da_co:
                a.tap = ""
            da_co.add(a.ten_goc)


def ro_ri_tap_goc(ds: list[Anh]) -> int:
    """Số nhóm ảnh nằm ở nhiều hơn một tập trong cách chia có sẵn của bộ ảnh."""
    tap: dict[int, set[str]] = {}
    for a in ds:
        tap.setdefault(a.nhom, set()).add(a.tap_goc)
    return sum(len(t) > 1 for t in tap.values())


def ghi_bo_chia(ds: list[Anh], ra: Path, chep: bool = False) -> Path:
    """Ghi theo cấu trúc Ultralytics. Mặc định tạo liên kết để khỏi nhân đôi ảnh."""
    if ra.exists() and any(ra.iterdir()):
        if not (ra / "data.yaml").exists():
            raise FileExistsError(f"{ra} đã có tệp khác, chọn thư mục --ra khác.")
        for ten in ("images", "labels"):
            shutil.rmtree(ra / ten, ignore_errors=True)
    for tap in (*TAP, BAI_XE):
        (ra / "images" / tap).mkdir(parents=True, exist_ok=True)
        (ra / "labels" / tap).mkdir(parents=True, exist_ok=True)
    for i, a in enumerate(ds):
        if not a.tap:
            continue
        ten = f"{i:06d}_{a.duong_dan.stem}"
        dich = ra / "images" / a.tap / (ten + a.duong_dan.suffix.lower())
        if chep:
            shutil.copy2(a.duong_dan, dich)
        else:
            try:
                dich.symlink_to(a.duong_dan.resolve())
            except OSError:  # Windows không cho tạo liên kết nếu thiếu quyền quản trị
                chep = True
                shutil.copy2(a.duong_dan, dich)
        dong = (f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for x, y, w, h in a.hop)
        (ra / "labels" / a.tap / (ten + ".txt")).write_text("".join(dong), encoding="utf-8")
    # Ultralytics chỉ biết ba tập train, val, test nên tập bãi xe có tệp yaml riêng.
    for ten, test in (("data.yaml", "test"), (f"{BAI_XE}.yaml", BAI_XE)):
        (ra / ten).write_text(
            f'path: "{ra.resolve().as_posix()}"\ntrain: images/train\nval: images/val\ntest: images/{test}\nnames:\n  0: bien_so\n',
            encoding="utf-8",
        )
    return ra / "data.yaml"


def bang_thong_ke(ds: list[Anh]) -> pd.DataFrame:
    dong = []
    for tap in (*TAP, BAI_XE):
        anh = [a for a in ds if a.tap == tap]
        if not anh:
            continue
        dai = sum(la_bien_dai(h, a.rong, a.cao) for a in anh for h in a.hop)
        tong = sum(len(a.hop) for a in anh)
        dong.append(
            {
                "tap": tap,
                "so_anh": len(anh),
                "anh_goc": so_anh_goc(anh),
                "anh_khong_bien": sum(not a.hop for a in anh),
                "so_bien": tong,
                "bien_dai": dai,
                "bien_vuong": tong - dai,
            }
        )
    return pd.DataFrame(dong)


def ve_mau(ds: list[Anh], tep: Path, so_anh: int = 24, seed: int = 0) -> None:
    """Lưới ảnh kèm hộp nhãn để soát bằng mắt."""
    chon = random.Random(seed).sample(ds, min(so_anh, len(ds)))
    cot = 6
    hang = -(-len(chon) // cot)
    hinh, truc = plt.subplots(hang, cot, figsize=(cot * 2.6, hang * 2.6), squeeze=False)
    for t in truc.flat:
        t.axis("off")
    for t, a in zip(truc.flat, chon):
        with Image.open(a.duong_dan) as f:
            anh = ImageOps.exif_transpose(f).convert("RGB")
        anh.thumbnail((640, 640))
        t.imshow(anh)
        for x, y, w, h in a.hop:
            t.add_patch(
                plt.Rectangle(
                    ((x - w / 2) * anh.width, (y - h / 2) * anh.height),
                    w * anh.width,
                    h * anh.height,
                    fill=False,
                    ec="lime",
                    lw=1.5,
                )
            )
        t.set_title(a.ten_goc[:22], fontsize=7)
    hinh.tight_layout()
    hinh.savefig(tep, dpi=110)
    plt.close(hinh)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nguon", help=f"thư mục bộ ảnh, bỏ trống thì lấy {BO_KAGGLE} qua kagglehub")
    ap.add_argument("--them", nargs="*", metavar="THƯ_MỤC", help=f"thêm ảnh bãi xe, không ghi thư mục thì tải {' và '.join(BO_THEM)}")
    ap.add_argument("--ra", type=Path, default=Path("du_lieu/chia"), help="nơi ghi bộ đã chia")
    ap.add_argument("--bao-cao", type=Path, default=Path("ket_qua/du_lieu"), help="nơi ghi bảng và ảnh soát nhãn")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chep", action="store_true", help="chép ảnh thay vì tạo liên kết")
    args = ap.parse_args()

    cac_nguon = [tim_nguon(args.nguon, BO_KAGGLE)]
    tat_ca = doc_bo_anh(cac_nguon[0])
    dung = [a for a in tat_ca if a.dung_duoc]
    if not dung:
        raise SystemExit("Không còn ảnh nào dùng được, xem lại đường dẫn và nhãn.")

    so_nhom = gom_nhom(dung)
    ro_ri = ro_ri_tap_goc(dung)
    chia_tap(dung, seed=args.seed)
    if args.them is not None:
        for thu_muc in args.them or [None] * len(BO_THEM):
            bo = BO_THEM[len(cac_nguon) - 1] if thu_muc is None else ""
            cac_nguon.append(tim_nguon(thu_muc, bo))
            them = doc_bo_anh(cac_nguon[-1], SO_LOP_THEM)
            chia_them(them)
            tat_ca += them
        dung = [a for a in tat_ca if a.dung_duoc]

    args.bao_cao.mkdir(parents=True, exist_ok=True)
    def ten(a: Anh) -> Path:
        return next(a.duong_dan.relative_to(n) for n in cac_nguon if a.duong_dan.is_relative_to(n))

    loi = [{"anh": ten(a), "loi": x, "bi_loai": not a.dung_duoc} for a in tat_ca for x in a.loi]
    pd.DataFrame(loi, columns=["anh", "loi", "bi_loai"]).to_csv(args.bao_cao / "loi_nhan.csv", index=False)
    pd.DataFrame(
        [
            {"anh": ten(a), "nhom": a.nhom, "tap_goc": a.tap_goc, "tap": a.tap or "bo", "loai": a.loai}
            for a in dung
        ]
    ).to_csv(args.bao_cao / "chia_tap.csv", index=False)
    bang = bang_thong_ke(dung)
    bang.to_csv(args.bao_cao / "thong_ke.csv", index=False)
    ve_mau(dung, args.bao_cao / "soat_nhan.png", seed=args.seed)
    yaml = ghi_bo_chia(dung, args.ra, chep=args.chep)

    print("Nguồn:", *cac_nguon)
    print(f"{len(tat_ca)} ảnh, loại {len(tat_ca) - len(dung)} ảnh, {len(loi)} lỗi nhãn (xem loi_nhan.csv)")
    print(f"Bộ đầu có {so_nhom} nhóm ảnh gốc; cách chia có sẵn có {ro_ri} nhóm nằm ở nhiều tập")
    print(f"Bỏ {sum(not a.tap for a in dung)} bản tăng cường khỏi val/test\n")
    print(bang.to_string(index=False))
    print(f"\nĐã ghi {yaml}")


if __name__ == "__main__":
    main()
