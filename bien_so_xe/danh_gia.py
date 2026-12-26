"""Đánh giá mô hình tìm biển trên tập test, tách riêng biển dài và biển vuông.

Chạy:
    python danh_gia.py --model ket_qua/tim_bien/weights/best.pt
    python danh_gia.py --model ket_qua/tim_bien/weights/best.pt --tap bai_xe
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ultralytics import YOLO

from du_lieu import DUOI_ANH, doc_nhan, la_bien_dai


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU giữa mọi cặp hộp x1y1x2y2, kết quả cỡ (len(a), len(b))."""
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    giao = np.prod(np.clip(br - tl, 0, None), axis=2)
    dt_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    dt_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return giao / (dt_a[:, None] + dt_b[None] - giao)


def ghep(du_doan: np.ndarray, that: np.ndarray, nguong: float = 0.5) -> np.ndarray:
    """Với mỗi biển thật, trả về chỉ số dự đoán khớp hoặc -1.

    Dự đoán phải xếp theo độ tin cậy giảm dần, mỗi dự đoán chỉ khớp một biển.
    """
    khop = np.full(len(that), -1)
    if not len(du_doan) or not len(that):
        return khop
    bang = iou(du_doan, that)
    for i in range(len(du_doan)):
        con = np.where(khop < 0, bang[i], -1.0)
        j = int(con.argmax())
        if con[j] >= nguong:
            khop[j] = i
    return khop


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("du_lieu/chia/data.yaml"))
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--tap", choices=("test", "bai_xe"), default="test")
    ap.add_argument("--ra", type=Path, help="mặc định ket_qua/danh_gia/<tập>")
    args = ap.parse_args()
    args.ra = args.ra or Path("ket_qua/danh_gia") / args.tap
    args.ra.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.model)
    do = model.val(
        data=str((args.data if args.tap == "test" else args.data.with_name(f"{args.tap}.yaml")).resolve()), split="test", imgsz=args.imgsz, device=args.device,
        project=str(args.ra.resolve()), name="val", exist_ok=True,
    )

    goc = args.data.parent
    dong, sot = [], []
    thua = 0
    tep_anh = sorted(p for p in (goc / "images" / args.tap).iterdir() if p.suffix.lower() in DUOI_ANH)
    for tep in tep_anh:
        kq = model.predict(str(tep), conf=args.conf, imgsz=args.imgsz, device=args.device, verbose=False)[0]
        cao, rong = kq.orig_shape
        hop, _ = doc_nhan((goc / "labels" / args.tap / f"{tep.stem}.txt").read_text(encoding="utf-8"))
        that = np.array(
            [[(x - w / 2) * rong, (y - h / 2) * cao, (x + w / 2) * rong, (y + h / 2) * cao] for x, y, w, h in hop]
        ).reshape(-1, 4)
        thu_tu = kq.boxes.conf.cpu().numpy().argsort()[::-1]
        du_doan = kq.boxes.xyxy.cpu().numpy()[thu_tu]
        khop = ghep(du_doan, that)
        thua += len(du_doan) - int((khop >= 0).sum())
        for h, k in zip(hop, khop):
            dong.append({"anh": tep.name, "loai": "dài" if la_bien_dai(h, rong, cao) else "vuông", "cao_px": h[3] * cao, "tim_thay": k >= 0})
        if (khop < 0).any():
            sot.append((kq.orig_img[..., ::-1], that, khop, du_doan))

    chi_tiet = pd.DataFrame(dong, columns=["anh", "loai", "cao_px", "tim_thay"])
    chi_tiet.to_csv(args.ra / "tung_bien.csv", index=False)
    theo_loai = chi_tiet.groupby("loai")["tim_thay"].agg(so_bien="size", tim_thay="sum").reset_index()
    theo_loai["recall_%"] = (100 * theo_loai["tim_thay"] / theo_loai["so_bien"]).round(1)
    theo_loai.to_csv(args.ra / "theo_loai.csv", index=False)
    tong = pd.DataFrame([{"mAP50": do.box.map50, "mAP50-95": do.box.map, "precision": do.box.mp, "recall": do.box.mr}])
    tong.round(4).to_csv(args.ra / "tong.csv", index=False)

    if sot:
        chon = sot[:12]
        hang = -(-len(chon) // 4)
        hinh, truc = plt.subplots(hang, 4, figsize=(14, 3.5 * hang), squeeze=False)
        for t in truc.flat:
            t.axis("off")
        for t, (anh, that, khop, du_doan) in zip(truc.flat, chon):
            t.imshow(anh)
            cac_hop = [(h, "yellow") for h in du_doan] + [(h, "lime" if k >= 0 else "red") for h, k in zip(that, khop)]
            for (x1, y1, x2, y2), mau in cac_hop:
                t.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=mau, lw=1.5))
        hinh.suptitle("Ảnh có biển bị sót (đỏ: sót, xanh: tìm được, vàng: dự đoán)")
        hinh.tight_layout()
        hinh.savefig(args.ra / "bien_bi_sot.png", dpi=110)
        plt.close(hinh)

    print(f"\nTập {args.tap}:")
    print(tong.round(4).to_string(index=False))
    print(f"\nỞ conf = {args.conf}, IoU = 0.5: sót {(~chi_tiet['tim_thay'].astype(bool)).sum()} biển, thừa {thua} hộp trên {len(tep_anh)} ảnh")
    print(theo_loai.to_string(index=False))


if __name__ == "__main__":
    main()
