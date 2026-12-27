"""So với CSV nhãn tại vạch B (giay,huong,bien). Mỗi lượt chỉ được ghép một lần."""

import argparse

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from doc_bien import chuan_hoa


def do(nhan, du_doan, sai_so=1.0):
    if not np.isfinite(sai_so) or sai_so <= 0:
        raise ValueError("Sai số thời gian phải dương")
    for b in (nhan, du_doan):
        if not b.huong.isin(["vao", "ra"]).all() or not np.isfinite(b.giay.astype(float)).all():
            raise ValueError("Hướng hoặc thời điểm không hợp lệ")
    t = np.abs(nhan.giay.to_numpy(float)[:, None] - du_doan.giay.to_numpy(float))
    hop = (nhan.huong.to_numpy()[:, None] == du_doan.huong.to_numpy()) & (t <= sai_so)
    # Ghép tối đa số lượt rồi tối thiểu hóa chênh thời gian, không dùng OCR để chọn cặp.
    i, j = linear_sum_assignment(np.where(hop, t / sai_so, len(nhan) + 1))
    i, j = i[hop[i, j]], j[hop[i, j]]
    a = nhan.bien.map(chuan_hoa).to_numpy()
    b = du_doan.bien.map(chuan_hoa).to_numpy()
    ro = du_doan.chac.astype(str).str.lower()
    if not ro.isin(["true", "false", "1", "0"]).all():
        raise ValueError("Cột chac không hợp lệ")
    chac = ro.isin(["true", "1"]).to_numpy()
    dung = (a[i] == b[j]) & (a[i] != "")
    thua = np.ones(len(b), dtype=bool)
    thua[j] = False
    trung = (hop & (a[:, None] == b) & (b != "")).any(0) & thua
    tu_dong = int((dung & chac[j]).sum())
    return {
        "thuc": len(a),
        "phat_hien": len(i),
        "sot": len(a) - len(i),
        "thua": int(thua.sum()),
        "nghi_trung": int(trung.sum()),
        "can_xem": int((~chac).sum()),
        "dung_bien": int(dung.sum()),
        "tu_dong_dung": tu_dong,
        "tu_dong_sai": int(chac.sum()) - tu_dong,
        "ty_le_dung_tu_dong": tu_dong / len(a) if len(a) else None,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("nhan")
    ap.add_argument("du_doan")
    ap.add_argument("--sai-so", type=float, default=1.0)
    args = ap.parse_args()
    print(
        do(
            *(pd.read_csv(p, keep_default_na=False, dtype={"bien": str}) for p in (args.nhan, args.du_doan)),
            args.sai_so,
        )
    )
