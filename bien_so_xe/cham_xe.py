"""Đọc lại các vùng đã được gắn với xe và đo trên tất cả ảnh, gồm cả ảnh sót."""
from pathlib import Path

import pandas as pd

from doc_bien import CONF_CHU, chon_chu, dung_dang, nap_hai_buoc
from du_lieu import doc_anh


def tong_hop(ds):
    ds = ds.copy()
    ds["co_xe"] = (ds.loai != 0) & ((ds.diem_xe >= 0.5) | (ds.so_bien > 0))
    ds["dung_loai"] = (ds.lop == ds.loai) & ds.co_xe
    ds["gan_bien"] = ds.so_bien > 0
    ds["co_nhan"] = ds.chu != ""
    ds["dung_chu"] = ds.co_nhan & (ds.chu == ds.doc)
    ds["dung_ca_hai"] = ds.dung_loai & ds.dung_chu
    ds["hien"] = ds.chac & ds.gan_bien & (ds.diem_xe >= 0.5) & (ds.diem_bien >= 0.5)
    ds["hien_dung"] = ds.hien & ds.dung_ca_hai
    ds["hien_sai"] = ds.hien & ~ds.dung_ca_hai & ds.co_nhan
    ds["chac_sai"] = ds.chac & ~ds.dung_ca_hai & ds.co_nhan
    ds["nhan_nham"] = (ds.lop == 0) & ds.gan_bien
    metrics = ["co_xe","dung_loai","gan_bien","co_nhan","dung_chu","dung_ca_hai","chac_sai","nhan_nham","hien","hien_dung","hien_sai"]
    nhom = ds.groupby("nhom")
    bang = nhom[metrics].sum().astype(int)
    bang.insert(0, "n", nhom.size())
    bang["phan_tram"] = (100*bang.dung_ca_hai / bang.co_nhan.where(bang.co_nhan > 0)).round(2)
    return bang


def cham(ra, tep, ten, device, output=None):
    ra = Path(ra)
    out = Path(output or ra)
    b = pd.read_csv(ra/"phat_hien.csv", keep_default_na=False, dtype={"chu":str})
    model = nap_hai_buoc(tep, device)
    co = b.anh_cat != ""
    b["doc"], b["diem_chu"] = "", 0.0
    for k in range(0, int(co.sum()), 32):
        nhom = b[co].iloc[k:k+32]
        anh = [doc_anh(ra/t) for t in nhom.anh_cat]
        if any(a is None for a in anh):
            raise ValueError("Thiếu ảnh cắt trong tập kiểm tra xe")
        doc = [chon_chu(p) for p in model.xac_suat(anh)]
        b.loc[nhom.index, "doc"] = [c for c, _ in doc]
        b.loc[nhom.index, "diem_chu"] = [p for _, p in doc]
    b["chac"] = (b.diem_chu >= CONF_CHU) & b.doc.map(dung_dang)
    bang = tong_hop(b)
    if not output:
        b.to_csv(out/f"chi_tiet_{ten}.csv", index=False)
    bang.to_csv(out/f"tong_{ten}.csv")
    print(ten, bang.to_string(), sep="\n", flush=True)
    return bang
