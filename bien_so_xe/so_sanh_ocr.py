"""Đo hai bộ trọng số trên cùng ảnh cắt. Chỉ dùng val để chọn ứng viên."""
import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from doc_bien import CONF_CHU, chon_chu, dung_dang, khoang_cach, nap_hai_buoc, ten_mo, them_le
from train_chat_luong import mau
from train_doc import chia, doc_bang, doc_them
from du_lieu import doc_anh


def tinh_huong(b, seed):
    # Giữ nguyên ba phép thử của do_ocr.py để đối chiếu.
    goc, nhoe, loa, toi = zip(*mau(b, seed))
    yield "goc", goc
    yield "nhoe", nhoe
    yield "loa", loa
    yield "toi", toi
    nho, nen, xien = [], [], []
    for a in goc:
        h, w = a.shape
        cao = 20 if w < 2 * h else 11
        nho.append(cv2.resize(a, (max(12, round(w * cao / h)), cao), interpolation=cv2.INTER_AREA))
        nen.append(cv2.imdecode(cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, 12])[1], 0))
        p = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        q = np.float32([[0, .22*h], [.68*w, 0], [.68*w, h], [0, .85*h]])
        xien.append(cv2.warpPerspective(a, cv2.getPerspectiveTransform(p, q),
                                        (max(1, round(.68*w)), h), borderMode=cv2.BORDER_REPLICATE))
    yield "nho", nho
    yield "jpeg", nen
    yield "xien", xien
    # Hai phép thử tách riêng, không gọi hàm nhoe của train.
    chay, mat_net = [], []
    for a in goc:
        h, w = a.shape
        cao_chu = h * (.4 if w < 2*h else .67)
        dai = max(3, 2*round(cao_chu*.22)+1)
        chay.append(cv2.blur(a, (dai, 1)))
        mat_net.append(cv2.GaussianBlur(a, (0, 0), sigmaX=max(.5, cao_chu*.085)))
    yield "chay_ngang", chay
    yield "mat_net", mat_net


def thong_ke(nhan, bang):
    doc, conf = zip(*(chon_chu(p) for p in bang))
    sai = np.array([khoang_cach(c, d) for c, d in zip(nhan, doc, strict=True)])
    chac = np.array([p >= CONF_CHU and dung_dang(d) for p, d in zip(conf, doc)])
    return dict(n=len(sai), dung=sum(sai == 0), cer=sai.sum()/sum(map(len, nhan)),
                chac_dung=sum(chac & (sai == 0)), chac_sai=sum(chac & (sai > 0))), sai


def khoang_tang(nhan, cu, moi):
    """Bootstrap theo biển. Các ảnh cùng chuỗi luôn được lấy lại cùng nhau."""
    _, nhom, n = np.unique(list(nhan), return_inverse=True, return_counts=True)
    tang = (moi == 0).astype(int) - (cu == 0).astype(int)
    chenhlech = np.bincount(nhom, weights=tang)
    rng = np.random.default_rng(42)
    # Chia lô để tránh tốn bộ nhớ khi đo nhiều nghìn biển.
    mau = []
    for _ in range(50):
        i = rng.integers(len(n), size=(100, len(n)))
        mau.extend(chenhlech[i].sum(axis=1) / n[i].sum(axis=1))
    duoi, tren = np.quantile(mau, [.025, .975])
    return dict(so_bien=len(n), tang_dpt=100*tang.mean(), duoi95=100*duoi, tren95=100*tren)


def nham(nhan, bang):
    """Chỉ thống kê vị trí lệch khi hai chuỗi dài bằng nhau. Không lưu số xe."""
    dem = Counter()
    for c, p in zip(nhan, bang, strict=True):
        d = chon_chu(p)[0]
        if len(c) == len(d):
            dem.update(a + ">" + b for a, b in zip(c, d) if a != b)
    return " ".join(f"{k}({v})" for k, v in dem.most_common(5))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("nguon", type=Path)
    ap.add_argument("--cu", type=Path, default=Path("ket_qua/doc_bien/doc_bien.pt"))
    ap.add_argument("--moi", type=Path)
    ap.add_argument("--tap", choices=["val", "test"], default="val")
    ap.add_argument("--ngoai", type=Path, help="CSV tep,chu ảnh cắt đã có lề, dùng cùng --tap test")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--ra", type=Path, required=True)
    args = ap.parse_args()
    b = doc_bang(args.nguon)
    if args.ra.suffix.lower() != ".csv" or args.ra.exists():
        ap.error("Cần đường dẫn CSV mới để tránh ghi đè kết quả")
    ngoai = None
    if args.ngoai:
        if args.tap != "test":
            ap.error("--ngoai chỉ đo sau khi đã chốt ứng viên")
        ngoai = doc_them(args.ngoai, set())
        if ngoai.empty or ngoai.chu.isin(b.chu).any() or ngoai.chu.duplicated().any():
            ap.error("Cần một ảnh cho mỗi biển độc lập với bộ gốc")
    b = b[chia(b) == args.tap]
    ds = {"cu": args.cu}
    if args.moi:
        ds["moi"] = args.moi
    for p in ds.values():
        if not ten_mo(p).is_file():
            ap.error(f"Thiếu mô hình phụ {ten_mo(p)}")
    models = {ten: nap_hai_buoc(p, args.device) for ten, p in ds.items()}
    dong = []

    def cac_tap():
        for kieu, anh in tinh_huong(b, 8 if args.tap == "val" else 9):
            yield kieu, anh, b.chu
        if ngoai is not None:
            yield "ngoai", [doc_anh(t) for t in ngoai.tep], ngoai.chu

    for kieu, anh, nhan in cac_tap():
        for ten, model in models.items():
            bang = model.xac_suat(anh)
            diem, sai = thong_ke(nhan, bang)
            diem["nham"] = nham(nhan, bang)
            if ten == "cu":
                cu = sai
            else:
                diem.update(khoang_tang(nhan, cu, sai))
                diem.update(sua_duoc=sum((cu > 0) & (sai == 0)), sai_moi=sum((cu == 0) & (sai > 0)))
            dong.append(dict(tap=args.tap, kieu=kieu, model=ten, **diem))
            print(pd.DataFrame(dong[-1:]).to_string(index=False), flush=True)
    args.ra.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dong).to_csv(args.ra, index=False)


if __name__ == "__main__":
    torch.set_num_threads(4)
    main()
