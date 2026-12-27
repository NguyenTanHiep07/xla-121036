"""Xuất OCR cho ONNX Runtime CPU và so đầu ra với PyTorch trước khi lưu."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from doc_bien import CAO, RONG, cac_ban, nap, thanh_tensor


class DocOnnx:
    def __init__(self, tep):
        import onnxruntime as ort

        opt = ort.SessionOptions()
        opt.intra_op_num_threads = min(4, torch.get_num_threads())
        self.phien = ort.InferenceSession(str(tep), sess_options=opt, providers=["CPUExecutionProvider"])

    def xac_suat(self, ds):
        kq = []
        for i in range(0, len(ds), 8):
            x = thanh_tensor([b for a in ds[i : i + 8] for b in cac_ban(a)])
            (y,) = self.phien.run(None, {"anh": x.numpy()})
            kq.extend(torch.from_numpy(y).softmax(-1).unflatten(0, (-1, 5)).mean(1).numpy())
        return kq


def xuat(model, tep):
    with TemporaryDirectory(dir=tep.parent) as tmp:
        tam = Path(tmp) / "doc.onnx"
        bat = torch.backends.mha.get_fastpath_enabled()
        try:
            torch.backends.mha.set_fastpath_enabled(False)
            torch.onnx.export(
                model.eval(),
                torch.zeros(2, 1, CAO, RONG),
                str(tam),
                opset_version=17,
                dynamo=False,
                input_names=["anh"],
                output_names=["logits"],
                dynamic_axes={"anh": {0: "batch"}, "logits": {0: "batch"}},
            )
        finally:
            torch.backends.mha.set_fastpath_enabled(bat)
        doc = DocOnnx(tam)
        rng = np.random.default_rng(123)
        for n in (1, 3):
            ds = [rng.integers(0, 256, (70, 180), dtype=np.uint8) for _ in range(n)]
            np.testing.assert_allclose(doc.xac_suat(ds), model.xac_suat(ds), atol=1e-5, rtol=1e-4)
        tam.replace(tep)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", type=Path)
    args = ap.parse_args()
    if args.model.suffix != ".pt":
        ap.error("Cần trọng số .pt")
    xuat(nap(args.model, "cpu"), args.model.with_suffix(".onnx"))
