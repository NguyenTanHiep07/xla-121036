"""Tạo ảnh thử có biển số nhưng biển không gắn trên xe.

Biển cắt từ ảnh thật của bộ biển số, ghép vào ảnh COCO val2017 (có nhãn bàn, ghế):
- khong_xe: biển trên bàn ghế, trong ảnh không có xe
- co_xe: biển trên bàn ghế, trong ảnh có xe ở chỗ khác
- truoc_xe: ghế mang biển đặt chắn trước một chiếc xe thật

Chạy:
    python tao_anh_ngoai_xe.py --data du_lieu/chia/data.yaml --tap test
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import time
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from du_lieu import DUOI_ANH, doc_anh, doc_nhan, ghi_anh

COCO = "https://s3.amazonaws.com/images.cocodataset.org"
TEN_XE = {"car", "motorcycle", "bus", "truck"}
TEN_DO_VAT = {"chair", "dining table", "bench", "couch"}


def tai(url: str, tep: Path) -> Path:
    if tep.exists():
        return tep
    tep.parent.mkdir(parents=True, exist_ok=True)
    tam = tep.with_suffix(".tam")
    for lan in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as r, tam.open("wb") as f:
                shutil.copyfileobj(r, f)
                can = int(r.headers.get("Content-Length") or 0)
            # Mạng đứt giữa chừng thì copyfileobj vẫn dừng êm, phải tự so cỡ tệp.
            if tam.stat().st_size >= can:
                tam.replace(tep)
                return tep
        except OSError:
            if lan == 3:
                raise
        time.sleep(2**lan)
    raise OSError(f"Tải {url} không trọn vẹn")


def doc_coco(kho: Path, phan: str = "val2017") -> tuple[dict, dict]:
    tep = kho / f"instances_{phan}.json"
    if not tep.exists():
        nen = tai(f"{COCO}/annotations/annotations_trainval2017.zip", kho / "annotations.zip")
        with zipfile.ZipFile(nen) as z:
            tam = tep.with_suffix(".tam")  # bị ngắt giữa chừng thì lần sau không đọc nhầm tệp dở
            tam.write_bytes(z.read(f"annotations/instances_{phan}.json"))
            tam.replace(tep)
    d = json.loads(tep.read_text())
    ten = {c["id"]: c["name"] for c in d["categories"]}
    anh = {i["id"]: i for i in d["images"]}
    nhan = defaultdict(list)
    for a in d["annotations"]:
        nhan[a["image_id"]].append({**a, "ten": ten[a["category_id"]]})
    return anh, dict(sorted(nhan.items()))


def doc_tap(goc: Path, tap: str):
    for tep in sorted((goc / "images" / tap).iterdir()):
        if tep.suffix.lower() in DUOI_ANH:
            hop, _ = doc_nhan((goc / "labels" / tap / f"{tep.stem}.txt").read_text(encoding="utf-8"))
            yield doc_anh(tep), hop


def cat_bien(goc: Path, tap: str) -> list[np.ndarray]:
    """Biển đủ lớn để đọc được và không quá xiên."""
    ra = []
    for anh, hop in doc_tap(goc, tap):
        cao, rong = anh.shape[:2]
        for x, y, w, h in hop:
            w, h = w * rong, h * cao
            if w >= 130 and (1.25 <= w / h <= 2.2 or w / h > 3.6):
                x1, y1 = int(x * rong - w / 2), int(y * cao - h / 2)
                ra.append(anh[y1 : y1 + int(h), x1 : x1 + int(w)].copy())
    return ra


def dan_bien(anh: np.ndarray, bien: np.ndarray, hop, rng: random.Random) -> tuple[np.ndarray, list[float]]:
    """Dán biển vào trong hộp (x, y, rộng, cao), xoay nhẹ và chỉnh sáng theo nền."""
    x, y, w, h = hop
    bw = min(max(w * rng.uniform(0.15, 0.4), 45), w * 0.8)
    bh = bw * bien.shape[0] / bien.shape[1]
    if bh > h * 0.7:
        bw, bh = bw * h * 0.7 / bh, h * 0.7
    goc = np.float32([[-bw, -bh], [bw, -bh], [bw, bh], [-bw, bh]]) / 2
    goc += np.float32([[rng.uniform(-0.08, 0.08) * bw, rng.uniform(-0.08, 0.08) * bh] for _ in range(4)])
    t = np.deg2rad(rng.uniform(-15, 15))
    goc = goc @ np.float32([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
    goc += np.float32([x + w * rng.uniform(0.3, 0.7), y + h * rng.uniform(0.25, 0.7)])

    # Nắn ở cỡ gấp 4 rồi thu nhỏ để mép biển không bị răng cưa.
    cao, rong = anh.shape[:2]
    to = cv2.resize(bien, (max(1, int(bw * 4)), max(1, int(bh * 4))), interpolation=cv2.INTER_AREA)
    nguon = np.float32([[0, 0], [to.shape[1], 0], [to.shape[1], to.shape[0]], [0, to.shape[0]]])
    m = cv2.getPerspectiveTransform(nguon, (goc * 4).astype(np.float32))
    lop = cv2.warpPerspective(to, m, (rong * 4, cao * 4))
    che = cv2.warpPerspective(np.full(to.shape[:2], 255, np.uint8), m, (rong * 4, cao * 4))
    lop = cv2.resize(lop, (rong, cao), interpolation=cv2.INTER_AREA)
    che = cv2.resize(che, (rong, cao), interpolation=cv2.INTER_AREA)[..., None] / 255
    sang = anh[max(0, int(y)) : int(y + h), max(0, int(x)) : int(x + w)].mean()
    lop = np.clip(lop * np.clip((sang / 110) ** 0.5, 0.6, 1.15), 0, 255)
    ra = (anh * (1 - che) + lop * che).astype(np.uint8)
    return ra, [*goc.min(axis=0).tolist(), *goc.max(axis=0).tolist()]


def dat_ghe(anh: np.ndarray, xe, ghe: np.ndarray, che: np.ndarray, bien: np.ndarray, rng: random.Random):
    """Đặt ghế đã cắt nền, có biển ở lưng ghế, vào trước xe (x1, y1, x2, y2)."""
    x1, y1, x2, y2 = xe
    ti_le = min((y2 - y1) * rng.uniform(0.45, 0.7) / ghe.shape[0], (x2 - x1) * 0.7 / ghe.shape[1])
    ghe = cv2.resize(ghe, None, fx=ti_le, fy=ti_le)
    h, w = ghe.shape[:2]
    che = cv2.resize(che, (w, h))
    bw = max(1, int(w * 0.4))
    bien = cv2.resize(bien, (bw, max(1, int(bw * bien.shape[0] / bien.shape[1]))), interpolation=cv2.INTER_AREA)
    bx = min(max(0, int(np.median(np.nonzero(che)[1])) - bw // 2), w - bw)
    by = max(0, int(h * 0.35) - bien.shape[0] // 2)
    bien = bien[: h - by]
    ghe[by : by + len(bien), bx : bx + bw] = bien
    che[by : by + len(bien), bx : bx + bw] = 255
    gx = min(max(0, int(rng.uniform(x1, x2 - w))), anh.shape[1] - w)
    gy = max(0, int(min(y2 - h * 0.95, anh.shape[0] - h)))
    a = che[..., None] / 255
    ra = anh.copy()
    ra[gy : gy + h, gx : gx + w] = ra[gy : gy + h, gx : gx + w] * (1 - a) + ghe * a
    return ra, [gx + bx, gy + by, gx + bx + bw, gy + by + len(bien)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("du_lieu/chia/data.yaml"))
    ap.add_argument("--tap", choices=("val", "test"), default="test")
    ap.add_argument("--kho", type=Path, default=Path("du_lieu/coco"), help="nơi lưu ảnh COCO tải về")
    ap.add_argument("--ra", type=Path, default=Path("du_lieu/ngoai_xe"))
    ap.add_argument("--model-xe", default="yolo26m.pt")
    args = ap.parse_args()

    # Val và test dùng ảnh nền khác nhau để ngưỡng chọn trên val không dính tới test.
    phan = 0 if args.tap == "val" else 1
    rng = random.Random(phan)
    goc = args.data.parent
    anh_coco, nhan = doc_coco(args.kho)
    bien = cat_bien(goc, args.tap)

    nen = {"khong_xe": [], "co_xe": []}
    for ma, ds in nhan.items():
        dt = anh_coco[ma]["width"] * anh_coco[ma]["height"]
        cho = [a["bbox"] for a in ds if a["ten"] in TEN_DO_VAT and not a["iscrowd"] and a["bbox"][2] * a["bbox"][3] > 0.06 * dt]
        if cho:
            nen["co_xe" if any(a["ten"] in TEN_XE for a in ds) else "khong_xe"].append((ma, cho))
    nen = {k: v[phan::2] for k, v in nen.items()}
    nen["khong_xe"] = rng.sample(nen["khong_xe"], 200)

    ghe = [
        a
        for ds in nhan.values()
        for a in ds
        if a["ten"] in ("chair", "bench") and not a["iscrowd"] and len(a["segmentation"]) == 1
        and a["bbox"][2] > 150 and a["bbox"][3] > 180 and a["area"] > 0.4 * a["bbox"][2] * a["bbox"][3]
    ][phan::2]

    def lay(ma: int) -> np.ndarray:
        return doc_anh(tai(f"{COCO}/val2017/{ma:012d}.jpg", args.kho / "anh" / f"{ma}.jpg"))

    can = [ma for v in nen.values() for ma, _ in v] + [a["image_id"] for a in ghe]
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda ma: tai(f"{COCO}/val2017/{ma:012d}.jpg", args.kho / "anh" / f"{ma}.jpg"), set(can)))

    ra = args.ra / args.tap
    shutil.rmtree(ra / "images", ignore_errors=True)
    (ra / "images").mkdir(parents=True)
    dong = []

    def ghi(ten: str, kieu: str, anh: np.ndarray, hop: list[float]) -> None:
        ghi_anh(ra / "images" / f"{ten}.jpg", anh)
        dong.append([f"{ten}.jpg", kieu, *hop])

    for kieu, ds in nen.items():
        for ma, cho in ds:
            ghi(f"{kieu}_{ma}", kieu, *dan_bien(lay(ma), rng.choice(bien), rng.choice(cho), rng))

    from ultralytics import YOLO

    model = YOLO(args.model_xe)
    for i, (anh, _) in enumerate(doc_tap(goc, args.tap)):
        k = 900 / max(anh.shape[:2])
        anh = cv2.resize(anh, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        xe = model.predict(anh, conf=0.5, classes=[2, 3, 5, 7], verbose=False)[0].boxes.xyxy.cpu().numpy()
        xe = [h for h in xe if (h[2] - h[0]) * (h[3] - h[1]) > 0.25 * anh.shape[0] * anh.shape[1]]
        if not xe:
            continue
        a = rng.choice(ghe)
        nguon = lay(a["image_id"])
        che = np.zeros(nguon.shape[:2], np.uint8)
        cv2.fillPoly(che, [np.array(a["segmentation"][0]).reshape(-1, 2).astype(np.int32)], 255)
        x, y, w, h = map(int, a["bbox"])
        to = max(xe, key=lambda h: (h[2] - h[0]) * (h[3] - h[1]))
        ghi(f"truoc_xe_{i}", "truoc_xe", *dat_ghe(anh, to, nguon[y : y + h, x : x + w].copy(), che[y : y + h, x : x + w].copy(), rng.choice(bien), rng))

    bang = pd.DataFrame(dong, columns=["anh", "kieu", "x1", "y1", "x2", "y2"])
    bang.to_csv(ra / "bien.csv", index=False)
    print(bang["kieu"].value_counts().to_string())
    print(f"Đã ghi {ra}")


if __name__ == "__main__":
    main()
