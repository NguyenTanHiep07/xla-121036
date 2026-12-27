"""Theo dõi xe qua hai vạch bằng ByteTrack. Tệp video chỉ xuất CSV, camera ghi SQLite."""

import argparse
import os
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker

from nhan_bien import XE, XE_DAP, NhanBien, cat, cau_hinh, ten_loai, tuy_chon
from nhan_bien_video import (
    GIAY_CHAM,
    Camera,
    VetBien,
    doc_vung,
    ghi_duoc,
    khung_tu_tep,
    mo_nguon,
    trong_vung,
)
from so_xe import HUONG, THU_MUC, SoXe


def mau_xe(anh, hop):
    """Histogram màu ở giữa xe, có nhóm riêng cho xám, trắng, đen."""
    x, y, r, d = hop
    dx, dy = (r - x) * 0.2, (d - y) * 0.2
    a = cat(anh, (x + dx, y + dy, r - dx, d - dy))
    h, s, v = cv2.split(cv2.cvtColor(a, cv2.COLOR_BGR2HSV))
    nhom = np.where((s < 45) | (v < 45), 12 + v // 85, h // 15)
    return np.bincount(nhom.ravel(), minlength=16).astype(np.float32) / h.size


@dataclass
class Luot:
    vet: VetBien
    cuoi: float
    giua: bool = False
    nghi: bool = False


class Cong:
    def __init__(self, truc, a, b, huong, vung=(0, 0, 1, 1), gian_doan=1.0):
        if truc not in ("x", "y") or huong not in HUONG or not (0 <= a <= 1 and 0 <= b <= 1 and a != b):
            raise ValueError("Vạch A và B phải khác nhau, thuộc [0,1]")
        self.truc, self.a, self.b = truc, a, b
        self.huong, self.vung, self.gian_doan = huong, vung, gian_doan
        self.tracker = BYTETracker(
            SimpleNamespace(
                track_high_thresh=0.25,
                track_low_thresh=0.1,
                new_track_thresh=0.35,
                track_buffer=20,
                match_thresh=0.8,
                fuse_score=True,
            )
        )
        self.ds = {}
        self.lan_truoc = 0.0

    def cap_nhat(self, t, anh, vat, bien):
        # Máy chậm thì hai khung liền nhau đã cách nhau quá gian_doan. Xe vẫn có ở khung liền trước thì chờ lâu hơn.
        han = max(self.gian_doan, GIAY_CHAM)
        self.ds = {k: v for k, v in self.ds.items() if t - v.cuoi <= (han if v.cuoi >= self.lan_truoc else self.gian_doan)}
        self.lan_truoc = t
        if anh is None:
            self.ds.clear()
            self.tracker.reset()
            return
        xe = [v for v in vat if v.lop in XE | XE_DAP and trong_vung(v.hop, self.vung, anh)]
        hop = np.array([[*v.hop, v.conf, v.lop] for v in xe], np.float32).reshape(-1, 6)
        for row in self.tracker.update(Boxes(hop, anh.shape[:2])):
            k, i = int(row[4]), int(row[-1])
            v = xe[i]
            x, y, r, d = v.hop
            tam = (x + r) / (2 * anh.shape[1]) if self.truc == "x" else (y + d) / (2 * anh.shape[0])
            vi_tri = (tam - self.a) / (self.b - self.a)
            if vi_tri <= 0 and (k not in self.ds or self.ds[k].giua):
                self.ds[k] = Luot(VetBien(v.hop, t, t), t)
            if k not in self.ds:
                continue
            luot = self.ds[k]
            luot.cuoi = t
            vet = luot.vet
            ds = [b for b in bien if b["xe"] is v]
            if len(ds) == 1:
                b = ds[0]
                if b["chac"] and vet.ro and b["chu"] not in vet.ro:
                    luot.nghi = True
                vet.them(b, t)
                vet.giu_anh(b, anh, b["conf_chu"] * b.get("chat_luong", 1.0))
                vet.loai = ten_loai(v, b)
            elif ds:
                luot.nghi = True
            if 0 < vi_tri < 1:
                luot.giua = True
            if vi_tri >= 1:
                del self.ds[k]
                # Bỏ qua giữa hai vạch do thiếu frame thì yêu cầu kiểm tra.
                chac = ghi_duoc(vet) and luot.giua and not luot.nghi
                _, canh, bien_so = vet.ro_nhat or (0, anh, cat(anh, v.hop))
                event = {
                    "giay": t,
                    "id": k,
                    "huong": self.huong,
                    "bien": vet.chu,
                    "chac": chac,
                    "loai": vet.loai or ten_loai(v),
                }
                yield event, mau_xe(anh, v.hop), canh, bien_so


def chay(may, cong, khung, so=None):
    for t, anh in khung:
        bat_dau = time.perf_counter()
        vat, bien = may(anh) if anh is not None else ([], [])
        ds = []
        for e, mau, canh, cat_bien in cong.cap_nhat(t, anh, vat, bien):
            if so is not None:
                ma, ly_do = so.ghi_cong(e["huong"], e["bien"], e["chac"], e["loai"], mau, datetime.now())
                so.luu_anh(ma, canh, cat_bien)
                if ly_do:
                    e["chac"] = False
                print(ma, "cần xem lại" if not e["chac"] else "đã ghi", ly_do, flush=True)
            ds.append(e)
        yield ds, 1000 * (time.perf_counter() - bat_dau)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("nguon", help="video, webcam hoặc ENV để lấy URL từ biến CAMERA_URL")
    ap.add_argument("--truc", choices=["x", "y"], default="y")
    ap.add_argument("--vach", type=float, nargs=2, required=True, metavar=("A", "B"))
    ap.add_argument("--huong", choices=HUONG, required=True)
    ap.add_argument("--vung", type=doc_vung, default=(0, 0, 1, 1))
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-doc", required=True)
    ap.add_argument("--model-nen")
    ap.add_argument("--model-xe", default="yolo26m.pt")
    ap.add_argument("--device")
    ap.add_argument("--buoc", type=int, default=1)
    ap.add_argument("--so", type=Path, default=THU_MUC)
    ap.add_argument("--ra", type=Path, default=Path("ket_qua/cong"))
    ap.add_argument("--giu-ngay", type=int, default=0)
    tuy_chon(ap)
    args = ap.parse_args()
    if args.buoc < 1 or args.giu_ngay < 0:
        ap.error("Bước phải dương và ngày lưu không âm")
    os.umask(0o077)
    cong = Cong(args.truc, *args.vach, args.huong, args.vung)
    nguon = os.environ.get("CAMERA_URL", "") if args.nguon == "ENV" else args.nguon
    tep = nguon and "://" not in nguon and Path(nguon).is_file()
    if not tep and not (nguon.isdigit() or nguon.startswith(("rtsp://", "http://", "https://"))):
        ap.error("Không thấy video hoặc địa chỉ camera hợp lệ")
    may = NhanBien(args.model, args.model_xe, device=args.device, model_doc=args.model_doc, model_nen=args.model_nen)
    cau_hinh(may, args)
    vao = mo_nguon(int(nguon) if nguon.isdigit() and not tep else nguon)
    if not vao.isOpened():
        raise SystemExit("Không mở được nguồn")
    if not tep:
        so = SoXe(args.so)
        ngay = None
        print(f"Đang xem camera, ghi xe {'vào' if args.huong == 'vao' else 'ra'} ở {so.thu_muc}, bấm Ctrl+C để dừng", flush=True)
        try:
            for _ in chay(may, cong, Camera(nguon, vao).cac_khung(), so):
                if args.giu_ngay and ngay != datetime.now().date():
                    ngay = datetime.now().date()
                    so.xoa_anh_cu(args.giu_ngay)
        except KeyboardInterrupt:
            print("Đã dừng.")
        return
    ds, ms = [], []
    try:
        fps = vao.get(cv2.CAP_PROP_FPS) or 25
        for su_kien, dt in chay(may, cong, khung_tu_tep(vao, fps, args.buoc)):
            ds.extend(su_kien)
            ms.append(dt)
    finally:
        vao.release()
    if not ms:
        raise SystemExit("Không đọc được khung hình")
    args.ra.mkdir(parents=True, exist_ok=True)
    ten = Path(nguon).stem
    pd.DataFrame(ds, columns=["giay", "id", "huong", "bien", "chac", "loai"]).to_csv(
        args.ra / f"{ten}.csv", index=False
    )
    pd.DataFrame({"ms": ms}).to_csv(args.ra / f"{ten}_ms.csv", index=False)
    print(f"{len(ds)} lượt, {len(ms)} khung, {1000 / np.mean(ms):.2f} FPS xử lý, P95 {np.percentile(ms, 95):.1f} ms")


if __name__ == "__main__":
    main()
