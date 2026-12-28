"""Đo chuỗi tìm xe, xác định loại, gắn biển và đọc chữ trên ảnh có nhãn."""
import argparse
from pathlib import Path

import cv2
import pandas as pd

from doc_bien import chuan_hoa
from du_lieu import doc_anh
from nhan_bien import NhanBien, XE, XE_DAP, cat, dien_tich


def xe_chinh(vat, bien):
    """Một mục tiêu chính mỗi ảnh. Không dùng nhãn để chọn hộp."""
    co_bien = [b for b in bien if b["xe"]]
    if co_bien:
        b = max(co_bien, key=lambda b: dien_tich(b["hop"]) * b["conf"])
        return b["xe"], b
    xe = [v for v in vat if v.lop in XE | XE_DAP and v.conf >= 0.5]
    return max(xe, key=lambda v: dien_tich(v.hop) * v.conf, default=None), None


def do_xe(may, tep, ra):
    ds = pd.read_csv(tep, keep_default_na=False, dtype={"chu": str})
    dong = []
    for i, r in enumerate(ds.itertuples()):
        a = doc_anh(tep.parent / r.tep)
        if a is None:
            raise ValueError(f"Không mở được {r.tep}")
        vat, bien = may(a)
        xe, b = xe_chinh(vat, bien)
        ten = ""
        if b:
            ten = f"cat_{i}.png"
            if not cv2.imwrite(str(ra / ten), cat(a, b["hop"])):
                raise OSError(ten)
        dong.append(dict(tep=r.tep, nhom=r.nhom, lop=r.lop, chu=chuan_hoa(r.chu),
                         loai=xe.lop if xe else 0, diem_xe=xe.conf if xe else 0,
                         diem_bien=b["conf"] if b else 0, anh_cat=ten,
                         so_bien=sum(1 for v in bien if v["xe"])))
        if (i+1) % 25 == 0:
            print(f"Đã xử lý {i+1}/{len(ds)}", flush=True)
    return pd.DataFrame(dong)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("nhan", type=Path, help="CSV tep,nhom,lop,chu. Lớp 0 cho ảnh không có xe.")
    ap.add_argument("--ra", required=True, type=Path)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--doc", type=Path, nargs="+", default=[Path("ket_qua/doc_bien/doc_bien.pt")])
    args = ap.parse_args()
    args.ra.mkdir(parents=True, exist_ok=False)
    may = NhanBien("ket_qua/tim_bien/weights/best.pt", model_nen="ket_qua/nen/weights/best.pt", device=args.device)
    b = do_xe(may, args.nhan, args.ra)
    b.to_csv(args.ra / "phat_hien.csv", index=False)
    from cham_xe import cham
    for tep in args.doc:
        cham(args.ra, tep, tep.parent.name, args.device)


if __name__ == "__main__":
    main()
