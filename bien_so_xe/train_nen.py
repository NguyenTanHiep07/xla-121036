"""Train mô hình nhìn nền quanh biển để biết biển đang gắn trên xe hay trên thứ khác.

Luật tìm bàn ghế trong nhan_bien.py bỏ sót nhiều khi ghế đứng chắn ngay trước xe. Mô hình này
xem một ô vuông quanh biển, phần biển được tô xám để chỉ còn nền mà đoán.
- xe: quanh biển thật trong tập train, và chỗ bất kỳ trên thân xe trong COCO train2017
- khac: trên bàn, ghế, người, đồ vật khác, chỗ bất kỳ trong ảnh không có xe (tường, sàn, cây...),
  và đồ vật hoặc tấm bìa ghép chắn trước xe

Chạy:
    python train_nen.py --data du_lieu/chia/data.yaml
"""

from __future__ import annotations

import argparse
import random
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from du_lieu import doc_anh, ghi_anh
from nhan_bien import cat_nen
from tao_anh_ngoai_xe import COCO, TEN_DO_VAT, TEN_XE, doc_coco, doc_tap, tai

TEN_KHAC = {"person", "bed", "tv", "refrigerator", "suitcase", "toilet", "potted plant", "dog", "backpack", "laptop", "oven"}
TEN_CHAN = {"chair", "bench", "couch", "dining table", "person", "suitcase", "backpack", "refrigerator", "tv", "potted plant"}
PHAN = "train2017"


def mat_na(a: dict, co) -> np.ndarray:
    m = np.zeros(co[:2], np.uint8)
    cv2.fillPoly(m, [np.array(s).reshape(-1, 2).astype(np.int32) for s in a["segmentation"]], 1)
    return m


def hop_gia(x: float, y: float, w: float, rng: random.Random) -> tuple[float, float, float, float]:
    """Hộp cỡ như biển số: dài một dòng hoặc vuông hai dòng, tâm ở (x, y)."""
    h = w / (rng.uniform(3.2, 4.7) if rng.random() < 0.35 else rng.uniform(0.8, 2.0))
    return x - w / 2, y - h / 2, x + w / 2, y + h / 2


def diem_trong(m: np.ndarray, rng: random.Random) -> tuple[int, int]:
    ys, xs = np.nonzero(m)
    i = rng.randrange(len(xs))
    return int(xs[i]), int(ys[i])


def dan_vat(anh: np.ndarray, xe, vat: np.ndarray, che: np.ndarray, rng: random.Random):
    """Đặt đồ vật cắt nền trước xe, trả về ảnh và hộp của đồ vật."""
    x1, y1, x2, y2 = xe
    k = min((y2 - y1) * rng.uniform(0.35, 0.9) / vat.shape[0], (x2 - x1) * 0.9 / vat.shape[1])
    vat = cv2.resize(vat, None, fx=k, fy=k)
    h, w = vat.shape[:2]
    che = cv2.GaussianBlur(cv2.resize(che * 255, (w, h)), (3, 3), 0)
    gx = int(min(max(0, rng.uniform(x1, x2 - w)), max(0, anh.shape[1] - w)))
    gy = int(min(max(0, rng.uniform(y1 + (y2 - y1) * 0.2, y2 - h * 0.8)), max(0, anh.shape[0] - h)))
    ra = anh.copy()
    o = ra[gy : gy + h, gx : gx + w]
    a = che[: o.shape[0], : o.shape[1], None] / 255
    ra[gy : gy + h, gx : gx + w] = o * (1 - a) + vat[: o.shape[0], : o.shape[1]] * a
    return ra, (gx, gy, w, h), che


def dan_bia(anh: np.ndarray, bien, nguon: np.ndarray, rng: random.Random) -> np.ndarray:
    """Che quanh biển bằng một tấm cắt từ ảnh khác, như biển đóng lên tấm gỗ hay thùng giấy đứng trước xe."""
    cao, rong = anh.shape[:2]
    x, y = (bien[0] + bien[2]) / 2, (bien[1] + bien[3]) / 2
    canh = max(bien[2] - bien[0], bien[3] - bien[1])
    w, h = canh * rng.uniform(1.8, 4.5), canh * rng.uniform(1.8, 4.5)
    x1, x2 = max(0, int(x - w * rng.uniform(0.35, 0.65))), min(rong, int(x + w / 2))
    y1, y2 = max(0, int(y - h * rng.uniform(0.35, 0.65))), min(cao, int(y + h / 2))
    k = rng.uniform(0.3, 0.9) * min(nguon.shape[0] / (y2 - y1), nguon.shape[1] / (x2 - x1))
    lw, lh = max(2, int((x2 - x1) * k)), max(2, int((y2 - y1) * k))
    nx, ny = rng.randrange(nguon.shape[1] - lw + 1), rng.randrange(nguon.shape[0] - lh + 1)
    ra = anh.copy()
    ra[y1:y2, x1:x2] = cv2.resize(nguon[ny : ny + lh, nx : nx + lw], (x2 - x1, y2 - y1), interpolation=cv2.INTER_AREA)
    return ra


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("du_lieu/chia/data.yaml"))
    ap.add_argument("--kho", type=Path, default=Path("du_lieu/coco"))
    ap.add_argument("--anh-nen", type=Path, default=Path("du_lieu/nen"), help="nơi ghi các ô nền đã cắt")
    ap.add_argument("--so-anh-coco", type=int, default=2500, help="số ảnh COCO cho mỗi nhóm")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--device", default=None)
    ap.add_argument("--model-xe", default="yolo26s.pt")
    ap.add_argument("--ra", type=Path, default=Path("ket_qua"))
    args = ap.parse_args()
    from ultralytics import YOLO

    rng = random.Random(0)
    shutil.rmtree(args.anh_nen, ignore_errors=True)
    dem = {"xe": 0, "khac": 0}

    def ghi(lop: str, anh: np.ndarray, hop) -> None:
        o = cat_nen(anh, hop)
        # Một phần mười để theo dõi lúc train, không dùng để báo cáo.
        thu_muc = args.anh_nen / ("val" if dem[lop] % 10 == 0 else "train") / lop
        thu_muc.mkdir(parents=True, exist_ok=True)
        ghi_anh(thu_muc / f"{dem[lop]:05d}.jpg", o)
        dem[lop] += 1

    anh_coco, nhan = doc_coco(args.kho, PHAN)
    nhom = {"xe": [], "do_vat": [], "khac": [], "bat_ky": []}
    vat = []
    for ma, ds in nhan.items():
        dt = anh_coco[ma]["width"] * anh_coco[ma]["height"]
        ds = [a for a in ds if not a["iscrowd"]]
        co_xe = any(a["ten"] in TEN_XE for a in ds)
        for ten, loai, nho in (("xe", TEN_XE, 0.08), ("do_vat", TEN_DO_VAT, 0.06), ("khac", TEN_KHAC, 0.06)):
            cho = [a for a in ds if a["ten"] in loai and a["area"] > nho * dt]
            if cho and (ten == "xe" or not co_xe):
                nhom[ten].append((ma, cho))
        if not co_xe:
            nhom["bat_ky"].append((ma, None))
        vat += [
            a for a in ds
            if a["ten"] in TEN_CHAN and len(a["segmentation"]) == 1
            and a["bbox"][2] > 120 and a["bbox"][3] > 150 and a["area"] > 0.4 * a["bbox"][2] * a["bbox"][3]
        ]
    nhom = {k: rng.sample(v, min(len(v), args.so_anh_coco)) for k, v in nhom.items()}
    vat = rng.sample([a for a in vat if a["ten"] != "person"], args.so_anh_coco // 2) + rng.sample(
        [a for a in vat if a["ten"] == "person"], args.so_anh_coco // 10
    )

    def tep(ma: int) -> Path:
        return args.kho / "anh_train" / f"{ma}.jpg"

    can = {ma for v in nhom.values() for ma, _ in v} | {a["image_id"] for a in vat}
    print(f"Tải {len(can)} ảnh COCO")
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(lambda ma: tai(f"{COCO}/{PHAN}/{ma:012d}.jpg", tep(ma)), sorted(can)))

    for ten, ds in nhom.items():
        for ma, cho in ds:
            anh = doc_anh(tep(ma))
            if ten == "bat_ky":
                rong = anh.shape[1] * rng.uniform(0.05, 0.3)
                ghi("khac", anh, hop_gia(rng.uniform(0.1, 0.9) * anh.shape[1], rng.uniform(0.1, 0.9) * anh.shape[0], rong, rng))
                continue
            a = rng.choice(cho)
            m = mat_na(a, anh.shape)
            if not m.any():
                continue
            rong = a["bbox"][2] * (rng.uniform(0.1, 0.35) if ten == "xe" else rng.uniform(0.12, 0.6))
            # Không để ô nền tràn quá nhiều ra ngoài ảnh, kẻo mô hình học theo viền xám.
            rong = min(max(rong, 16), 0.2 * anh.shape[1])
            ghi("xe" if ten == "xe" else "khac", anh, hop_gia(*diem_trong(m, rng), rong, rng))

    # Ảnh có biển: quanh biển thật là xe, chỗ ngoài xe và trên đồ vật ghép vào là khác.
    vat_cat = []
    for a in vat:
        anh = doc_anh(tep(a["image_id"]))
        x, y, w, h = map(int, a["bbox"])
        vat_cat.append((anh[y : y + h, x : x + w].copy(), mat_na(a, anh.shape)[y : y + h, x : x + w].copy()))
    model = YOLO(args.model_xe)
    for anh, hop in doc_tap(args.data.parent, "train"):
        k = min(1.0, 900 / max(anh.shape[:2]))
        anh = cv2.resize(anh, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        cao, rong = anh.shape[:2]
        bien = [((x - w / 2) * rong, (y - h / 2) * cao, (x + w / 2) * rong, (y + h / 2) * cao) for x, y, w, h in hop]
        for h in bien[:3]:
            if h[2] - h[0] >= 14:
                ghi("xe", anh, h)
        xe = model.predict(anh, conf=0.25, classes=[2, 3, 5, 7], device=args.device, verbose=False)[0].boxes.xyxy.cpu().numpy()
        nen = np.ones((cao, rong), np.uint8)
        for x1, y1, x2, y2 in xe.astype(int):
            nen[max(0, y1) : y2, max(0, x1) : x2] = 0
        if len(xe) and nen.mean() > 0.2 and rng.random() < 0.5:
            ghi("khac", anh, hop_gia(*diem_trong(nen, rng), rng.uniform(0.06, 0.2) * rong, rng))
        if bien and rng.random() < 0.4 and bien[0][2] - bien[0][0] >= 14:
            ghi("khac", dan_bia(anh, bien[0], doc_anh(tep(rng.choice(nhom["bat_ky"])[0])), rng), bien[0])
        to = [h for h in xe if (h[2] - h[0]) * (h[3] - h[1]) > 0.2 * cao * rong]
        if not to or not bien:
            continue
        ra, (gx, gy, gw, gh), che = dan_vat(anh, rng.choice(to), *rng.choice(vat_cat), rng)
        tren = che[: int(gh * 0.75)] > 128
        if tren.any():
            x, y = diem_trong(tren, rng)
            ghi("khac", ra, hop_gia(gx + x, gy + y, gw * rng.uniform(0.2, 0.6), rng))
        # Đồ vật đứng cạnh nhưng không che biển thì biển vẫn là của xe.
        h = bien[0]
        if gx > h[2] or gx + gw < h[0] or gy > h[3] or gy + gh < h[1]:
            ghi("xe", ra, h)
    print(dem)

    YOLO("yolo26n-cls.pt").train(
        data=str(args.anh_nen.resolve()), epochs=args.epochs, imgsz=128, batch=64, device=args.device, seed=0,
        scale=0.3, erasing=0.2, project=str(args.ra.resolve()), name="nen", exist_ok=True,
    )


if __name__ == "__main__":
    main()
