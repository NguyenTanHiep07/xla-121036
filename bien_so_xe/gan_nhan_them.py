"""Lấy biển trong tập train của bộ tìm biển, nhờ mô hình đọc chữ gán nhãn để train thêm.

Bộ ảnh đọc chữ có ít biển xe máy chụp xiên và sê-ri hai chữ cái, còn bộ tìm biển có nhiều
nhưng không ghi biển số. Mỗi ảnh gốc ở đó có vài bản tăng cường nên cho các bản bỏ phiếu.

Chạy:
    python gan_nhan_them.py --model-doc ket_qua/doc_bien/doc_bien.pt
    (mở ket_qua/nhan_them/soat.png, sửa hoặc xóa dòng sai trong nhan.csv)
    python train_doc.py --them ket_qua/nhan_them/nhan.csv --tu ket_qua/doc_bien/doc_bien.pt
"""

from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from doc_bien import dung_dang, nap
from du_lieu import DUOI_ANH, doc_anh, doc_nhan, ghi_anh, ten_anh_goc

LE_CAT = 0.03  # chừa ít thôi, lúc train còn lấy dư thêm
RONG_MIN = 36
CONF_CHAC = 0.88


def cat_le(anh: np.ndarray, hop, le: float) -> np.ndarray:
    cao, rong = anh.shape[:2]
    x, y, w, h = hop[0] * rong, hop[1] * cao, hop[2] * rong * (0.5 + le), hop[3] * cao * (0.5 + le)
    return anh[max(0, int(y - h)) : int(y + h) + 1, max(0, int(x - w)) : int(x + w) + 1]


def bo_phieu(nhom: pd.DataFrame) -> str:
    """Chuỗi được các bản của cùng một biển đồng ý nhất, rỗng nếu chưa đủ chắc."""
    phieu = Counter()
    for chu, conf in zip(nhom["chu"], nhom["conf"]):
        phieu[chu] += conf**2
    chu = phieu.most_common(1)[0][0]
    cung = nhom[nhom["chu"] == chu]
    du = len(cung) >= 2 or len(nhom) == 1
    return chu if du and cung["conf"].max() >= CONF_CHAC and dung_dang(chu) else ""


def ve_soat(b: pd.DataFrame, tep: Path, cot: int = 13) -> None:
    o = []
    for r in b.sort_values("rong", ascending=False).drop_duplicates("chu").sort_values("chu").itertuples():
        anh = doc_anh(tep.parent / r.tep)
        ti_le = min(120 / anh.shape[1], 72 / anh.shape[0])
        anh = cv2.resize(anh, None, fx=ti_le, fy=ti_le, interpolation=cv2.INTER_AREA)
        trang = np.full((92, 122, 3), 255, np.uint8)
        trang[: anh.shape[0], : anh.shape[1]] = anh
        cv2.putText(trang, r.chu.replace("Đ", "D"), (2, 89), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 255), 1, cv2.LINE_AA)
        o.append(trang)
    o += [np.full((92, 122, 3), 255, np.uint8)] * (-len(o) % cot)
    ghi_anh(tep, np.vstack([np.hstack(o[i : i + cot]) for i in range(0, len(o), cot)]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("du_lieu/chia/data.yaml"))
    ap.add_argument("--model-doc", type=Path, required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--ra", type=Path, default=Path("ket_qua/nhan_them"))
    args = ap.parse_args()

    model = nap(args.model_doc, args.device)
    (args.ra / "anh").mkdir(parents=True, exist_ok=True)
    goc = args.data.parent
    dong = []
    for tep in sorted((goc / "images/train").iterdir()):
        if tep.suffix.lower() not in DUOI_ANH:
            continue
        anh = doc_anh(tep)
        hop, _ = doc_nhan((goc / "labels/train" / f"{tep.stem}.txt").read_text(encoding="utf-8"))
        hop = [(i, h) for i, h in enumerate(hop) if h[2] * anh.shape[1] >= RONG_MIN]
        # Đọc ba lần với độ dư khác nhau, lấy lần chắc nhất.
        doc = model.doc([cat_le(anh, h, le) for _, h in hop for le in (0.03, 0.06, 0.09)])
        for n, (i, h) in enumerate(hop):
            chu, conf = max(doc[3 * n : 3 * n + 3], key=lambda d: d[1])
            ten = f"anh/{tep.stem}_{i}.png"
            ghi_anh(args.ra / ten, cat_le(anh, h, LE_CAT))
            anh_goc = re.sub(r"^\d+_", "", ten_anh_goc(tep.name))  # bỏ số thứ tự du_lieu.py thêm vào
            dong.append([ten, tep.name, anh_goc, h[2] * anh.shape[1], chu, conf])
    b = pd.DataFrame(dong, columns=["tep", "anh", "goc", "rong", "chu", "conf"])

    giu = []
    for _, nhom in b.groupby("goc"):
        if nhom["anh"].is_unique:  # ảnh gốc chỉ có một biển, các bản tăng cường là cùng một biển số
            nhom = nhom.assign(chu=bo_phieu(nhom))
        else:
            nhom = nhom[(nhom["conf"] >= CONF_CHAC) & nhom["chu"].map(dung_dang)]
        giu.append(nhom[nhom["chu"] != ""])
    if not sum(map(len, giu)):
        raise SystemExit("Không gán được biển nào, xem lại --model-doc và --data.")
    kq = pd.concat(giu)[["tep", "chu", "rong", "conf"]].round({"rong": 0, "conf": 3})
    kq.to_csv(args.ra / "nhan.csv", index=False)
    ve_soat(kq, args.ra / "soat.png")
    print(f"{len(b)} biển, gán được {len(kq)} ({kq['chu'].nunique()} biển số khác nhau), ghi ở {args.ra}")


if __name__ == "__main__":
    main()
