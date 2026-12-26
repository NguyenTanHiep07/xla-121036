"""Train YOLO26n tìm biển số.

Chạy thử cho chắc máy và dữ liệu ổn, rồi mới train đủ:
    python train.py --thu
    python train.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("du_lieu/chia/data.yaml"))
    ap.add_argument("--model", default="yolo26n.pt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default=None, help="0 là GPU đầu tiên, cpu nếu không có GPU")
    ap.add_argument("--ra", type=Path, default=Path("ket_qua"))
    ap.add_argument("--thu", action="store_true", help="2 epoch trên 10%% ảnh train")
    ap.add_argument("--tiep", type=Path, help="train tiếp từ last.pt của lần bị ngắt")
    args = ap.parse_args()

    if args.tiep:
        # data.yaml phải nằm đúng chỗ cũ, nên chạy lại du_lieu.py (cùng seed) trước.
        YOLO(args.tiep).train(resume=True)
        return
    if not args.data.exists():
        raise SystemExit(f"Chưa có {args.data}, chạy du_lieu.py trước.")

    model = YOLO(args.model)
    model.train(
        data=str(args.data.resolve()),
        epochs=2 if args.thu else args.epochs,
        fraction=0.1 if args.thu else 1.0,
        patience=20,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        seed=0,
        project=str(args.ra.resolve()),
        name="chay_thu" if args.thu else "tim_bien",
        exist_ok=args.thu,
    )
    # Train lần hai thì ultralytics ghi sang thư mục mới, đừng lấy nhầm best.pt cũ.
    print(f"Mô hình tốt nhất: {model.trainer.best}")


if __name__ == "__main__":
    main()
