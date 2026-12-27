"""Học phân biệt ảnh gốc và biến thể bị suy giảm, chia theo biển như train_doc."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from chat_luong import dac_trung, nap_diem
from du_lieu import doc_anh
from train_doc import chia, doc_bang, loa_den, nhoe, them_le


def mau(b, seed):
    rng = np.random.default_rng(seed)
    for t in b.tep:
        a = cv2.cvtColor(doc_anh(t), cv2.COLOR_BGR2GRAY)
        h, w = a.shape
        toi = a * rng.uniform(0.15, 0.45) + rng.normal(0, 6, a.shape)
        yield [
            them_le(x)
            for x in (
                a,
                nhoe(a, h * (0.45 if w < h * 2 else 0.75), rng),
                np.uint8(loa_den(a.astype(np.float32), rng)),
                np.uint8(toi.clip(0, 255)),
            )
        ]


def train(b, tep):
    # Logistic regression có điều chuẩn. Tổng trọng số nhóm ảnh xấu bằng nhóm gốc.
    x = np.array([[dac_trung(a) for a in nhom] for nhom in mau(b, 7)]).reshape(-1, 12)
    tb, sd = x.mean(0), x.std(0).clip(1e-6)
    x = np.column_stack(((x - tb) / sd, np.ones(len(x))))
    y = (np.arange(len(x)) % 4 == 0).astype(float)
    w = np.zeros(13)
    for _ in range(800):
        sai = (1 / (1 + np.exp(-np.clip(x @ w, -40, 40))) - y) * (1 + 2 * y)
        w -= 0.25 * (x.T @ sai / len(x) + 0.001 * w)
    he_so = w[:-1] / sd
    tep.write_text(json.dumps({"w": he_so.tolist(), "b": float(w[-1] - tb @ he_so)}, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("nguon", type=Path)
    ap.add_argument("--ra", type=Path, default=Path("chat_luong.json"))
    args = ap.parse_args()
    b = doc_bang(args.nguon)
    b["tap"] = chia(b)
    b = b[b.that]
    print(b.groupby("tap").size())
    train(b[b.tap == "train"], args.ra)
    diem = nap_diem(args.ra)
    for tap, seed in [("val", 8), ("test", 9)]:
        d = np.array([[diem(a) for a in nhom] for nhom in mau(b[b.tap == tap], seed)])
        print(tap, "gốc cao hơn nhòe, lóa, tối", (d[:, :1] > d[:, 1:]).sum(0), "/", len(d))
