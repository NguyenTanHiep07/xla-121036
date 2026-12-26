"""Đo xem việc bắt buộc có xe loại được bao nhiêu biển đặt ngoài xe, và làm mất bao nhiêu biển thật.

Chạy tao_anh_ngoai_xe.py trước, rồi:
    python danh_gia_xe.py --model ket_qua/tim_bien/weights/best.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from danh_gia import ghep
from du_lieu import doc_anh, ghi_anh
from nhan_bien import NhanBien, ve
from tao_anh_ngoai_xe import doc_tap


def hop_xyxy(ds) -> np.ndarray:
    return np.array(ds, dtype=float).reshape(-1, 4)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--model-xe", default="yolo26m.pt")
    ap.add_argument("--model-nen", type=Path, help="mô hình của train_nen.py, bỏ trống thì không dùng")
    ap.add_argument("--data", type=Path, default=Path("du_lieu/chia/data.yaml"))
    ap.add_argument("--ngoai-xe", type=Path, default=Path("du_lieu/ngoai_xe"))
    ap.add_argument("--tap", choices=("val", "test", "bai_xe"), default="test", help="bai_xe chỉ có biển trên xe, không có ảnh ghép bàn ghế")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--ra", type=Path, default=Path("ket_qua/danh_gia_xe"))
    args = ap.parse_args()
    (args.ra / "nhan_nham").mkdir(parents=True, exist_ok=True)
    for p in (args.ra / "nhan_nham").glob("*.jpg"):
        p.unlink()
    may = NhanBien(args.model, args.model_xe, args.imgsz, args.device, model_nen=args.model_nen)

    def do(anh: np.ndarray, that: np.ndarray) -> dict:
        # Chạy cả hai mô hình trên mọi ảnh để so được có và không có bước tìm xe.
        vat_the = may.tim_vat_the(anh)
        bien = sorted(may.tim_bien(anh), key=lambda b: -b[1])
        kq = [dict(zip(("xe", "ly_do"), may.xet(anh, h, vat_the)), hop=h, conf=c, chu="", chac=False) for h, c in bien]
        nhan = [b for b in kq if b["xe"]]
        return {
            "bien": len(that),
            "chi_tim_bien": int((ghep(hop_xyxy([b["hop"] for b in kq]), that) >= 0).sum()),
            "co_tim_xe": int((ghep(hop_xyxy([b["hop"] for b in nhan]), that) >= 0).sum()),
            # Dùng thẳng vị trí biển đúng, không phụ thuộc mô hình tìm biển mạnh hay yếu.
            "luat_xe": sum(may.xet(anh, h, vat_the)[0] is not None for h in that),
            "_ve": lambda: ve(anh, vat_the, kq),
        }

    dong = []
    for anh, hop in doc_tap(args.data.parent, args.tap):
        cao, rong = anh.shape[:2]
        that = hop_xyxy([[(x - w / 2) * rong, (y - h / 2) * cao, (x + w / 2) * rong, (y + h / 2) * cao] for x, y, w, h in hop])
        dong.append({"kieu": "tren_xe", **do(anh, that)})
    thu_muc = args.ngoai_xe / args.tap
    ghep_ghe = pd.read_csv(thu_muc / "bien.csv") if args.tap != "bai_xe" else pd.DataFrame()
    for r in ghep_ghe.itertuples():
        kq = do(doc_anh(thu_muc / "images" / r.anh), hop_xyxy([[r.x1, r.y1, r.x2, r.y2]]))
        if kq["co_tim_xe"]:
            ghi_anh(args.ra / "nhan_nham" / r.anh, kq["_ve"]())
        dong.append({"kieu": r.kieu, **kq})

    bang = pd.DataFrame(dong).drop(columns="_ve").groupby("kieu", sort=False).sum()
    bang.to_csv(args.ra / "tong.csv")
    print("Số biển được nhận. Dòng tren_xe càng cao càng tốt, ba dòng còn lại càng thấp càng tốt.")
    print(bang.to_string())


if __name__ == "__main__":
    main()
