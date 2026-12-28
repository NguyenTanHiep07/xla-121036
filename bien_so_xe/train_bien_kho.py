"""Thử tinh chỉnh riêng nhánh đọc lại. Luôn lưu cả cặp vào thư mục mới."""
import argparse
import hashlib
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn

from doc_bien import chon_may, ma_hoa, nap, ten_mo, thanh_tensor, them_le, ve_co_chuan
from train_doc import BoBien, bien_doi, chia, doc_bang, doc_them, doc_vnlp, nhoe


def anh_kho(a, rng, mat_net=False):
    """Pha ảnh nhỏ, nhòe do chuyển động/mất nét và phép tăng cường cũ."""
    if mat_net and rng.random() < .30:
        h, w = a.shape
        cao = h * (.38 if w < 2*h else .72)
        # Mất nét quang học, đôi khi đi cùng nhiễu cảm biến.
        a = cv2.GaussianBlur(a, (0, 0), sigmaX=max(.4, cao*rng.uniform(.035, .12)))
        if rng.random() < .4:
            a = np.clip(a + rng.normal(0, rng.uniform(1, 6), a.shape), 0, 255).astype(np.uint8)
        return ve_co_chuan(them_le(a))
    p = rng.random()
    if p < .3:
        return bien_doi(a, rng, True)
    h, w = a.shape
    hai_dong = w < 2*h
    if p < .65:
        cao = int(rng.integers(14, 27) if hai_dong else rng.integers(8, 16))
        a = cv2.resize(a, (max(12, round(w*cao/h)), cao), interpolation=cv2.INTER_AREA)
    else:
        a = nhoe(a, h * (.45 if hai_dong else .75), rng)
    if rng.random() < .25:
        a = cv2.imdecode(cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(55, 96))])[1], 0)
    return ve_co_chuan(them_le(a))


def du_lieu(nguon, vnlp, them, chi_nhan=False, giu_rieng=()):
    b = doc_bang(nguon)
    b["tap"] = chia(b)
    if vnlp:
        v = doc_vnlp(vnlp)
        b = pd.concat([b, v[v.tap != "train"] if chi_nhan else v], ignore_index=True)
    cam = set(b.loc[b.tap != "train", "chu"])
    for t in giu_rieng:
        cam.update(doc_them(t, set()).chu)
    train = b[(b.tap == "train") & ~b.chu.isin(cam)]
    if them:
        # Dùng nhãn đã duyệt, không bỏ các ca khó mà bản cũ tự tin đọc sai.
        train = pd.concat([train, *(doc_them(t, cam) for t in them)], ignore_index=True)
    return train, cam


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("nguon", type=Path)
    ap.add_argument("--vnlp", type=Path, help="Thư mục chứa ocr/train.csv, val.csv và test.csv")
    ap.add_argument("--chi-nhan", action="store_true", help="Chỉ dùng CSV của VNLP để lọc trùng, không đọc ảnh VNLP")
    ap.add_argument("--giu-rieng", type=Path, nargs="+", default=[], help="Các CSV tep,chu dành riêng để đo")
    ap.add_argument("--dau-van-tay", type=Path, help="SHA-256 của các chuỗi dành riêng cho đánh giá")
    ap.add_argument("--them", type=Path, nargs="+", help="CSV ảnh bổ sung đã kiểm tra, cột tep,chu")
    ap.add_argument("--tu", type=Path, default=Path("ket_qua/doc_bien/doc_bien.pt"))
    ap.add_argument("--device")
    ap.add_argument("--mat-net", action="store_true", help="Thêm ảnh mất nét Gaussian có nhiễu nhẹ")
    ap.add_argument("--buoc", type=int, default=240)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.00008)
    ap.add_argument("--lam-tron", type=float, default=0.05, help="Label smoothing")
    ap.add_argument("--ra", type=Path, required=True)
    args = ap.parse_args()
    if args.chi_nhan and not args.vnlp:
        ap.error("--chi-nhan cần --vnlp")
    if args.ra.exists() or args.buoc < 1 or args.batch < 1 or args.lr <= 0 or not 0 <= args.lam_tron < 1:
        ap.error("Cần thư mục đầu ra mới và tham số huấn luyện dương")
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    device = chon_may(args.device)
    model = nap(ten_mo(args.tu), device)
    train, cam = du_lieu(args.nguon, args.vnlp, args.them, args.chi_nhan, args.giu_rieng)
    chan = set()
    if args.dau_van_tay:
        chan = set(args.dau_van_tay.read_text().splitlines())
        train = train[~train.chu.map(lambda c: hashlib.sha256(c.encode()).hexdigest() in chan)]
    bo = BoBien(train, True)
    that = np.flatnonzero(train.that)
    dung = np.flatnonzero(~train.that)
    print(f"{len(that)} ảnh thật, {len(dung)} ảnh dựng. Máy {device}", flush=True)
    args.ra.mkdir(parents=True, exist_ok=False)
    model.train()
    for lop in model.modules():
        if isinstance(lop, nn.MultiheadAttention):
            lop.dropout = 0
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    lich = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.buoc, eta_min=args.lr/10)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=args.lam_tron)
    for step in range(1, args.buoc+1):
        x, y = [], []
        for _ in range(args.batch):
            i = rng.choice(that if rng.random() < 2/3 else dung)
            a, c = bo.anh[i], bo.chu[i]
            if bo.dung[i]:
                a, c = bo.kho.doi(bo.vi_tri[i], a, c, rng)
                if c in cam or (chan and hashlib.sha256(c.encode()).hexdigest() in chan):
                    a, c = bo.anh[i], bo.chu[i]
            x.append(anh_kho(a, rng, args.mat_net))
            y.append(ma_hoa(c))
        opt.zero_grad(set_to_none=True)
        pred = model(thanh_tensor(x).to(device))
        loss = loss_fn(pred.flatten(0, 1), torch.tensor(y, device=device).flatten())
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        lich.step()
        if step % 20 == 0 or step == args.buoc:
            print(f"Bước {step} | loss {loss.item():.4f}", flush=True)
    torch.save(model.cpu().state_dict(), args.ra / "doc_bien_mo.pt")
    shutil.copyfile(args.tu, args.ra / "doc_bien.pt")


if __name__ == "__main__":
    main()
