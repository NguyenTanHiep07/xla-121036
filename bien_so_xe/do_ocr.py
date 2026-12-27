"""Đo OCR trên ảnh thật và ba biến thể, hoặc chỉ đo tốc độ với trọng số khởi tạo."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from doc_bien import DocBien, chon_chu, khoang_cach, nap_hai_buoc
from doc_onnx import DocOnnx, xuat
from train_chat_luong import mau
from train_doc import chia, doc_bang


def do(model, ds, nhan=None):
    model.xac_suat(ds[:1])
    ms, doc = [], []
    for anh in ds:
        t = perf_counter()
        (bang,) = model.xac_suat([anh])
        ms.append((perf_counter() - t) * 1000)
        doc.append(chon_chu(bang)[0])
    print(f"{type(model).__name__} n={len(ds)} TB {np.mean(ms):.2f} ms P95 {np.percentile(ms, 95):.2f} ms")
    if nhan is not None:
        loi = [khoang_cach(c, d) for c, d in zip(nhan, doc)]
        print(f"Đúng {loi.count(0)}/{len(ds)}, CER {sum(loi) / sum(map(len, nhan)):.3%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("nguon", type=Path)
    ap.add_argument("--model", type=Path)
    ap.add_argument("--tap", choices=["val", "test"], default="val")
    args = ap.parse_args()
    torch.manual_seed(11)
    b = doc_bang(args.nguon)
    b = b[chia(b) == args.tap]
    nhom = list(zip(*mau(b, 9 if args.tap == "test" else 8)))
    if args.model:
        doc = DocOnnx(args.model) if args.model.suffix == ".onnx" else nap_hai_buoc(args.model, "cpu")
        for ten, ds in zip(["gốc", "nhòe", "lóa", "tối"], nhom):
            print(ten)
            do(doc, ds, b.chu.tolist())
    else:
        print("Chỉ đo tốc độ, trọng số khởi tạo")
        with TemporaryDirectory() as thu_muc:
            tep = Path(thu_muc) / "thu.onnx"
            model = DocBien().eval()
            xuat(model, tep)
            do(model, nhom[0])
            do(DocOnnx(tep), nhom[0])
