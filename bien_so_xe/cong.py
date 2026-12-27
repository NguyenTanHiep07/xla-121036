"""Theo dõi xe qua hai vạch bằng ByteTrack. Tệp video chỉ xuất CSV, camera ghi SQLite."""

import argparse
import os
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker

from nhan_bien import XE, XE_DAP, NhanBien, cat, cau_hinh, ten_loai, tuy_chon
from nhan_bien_video import (
    GIAY_DAU,
    GIAY_GOP,
    LECH_DAU,
    TEN_HAI_BANH,
    Camera,
    VetBien,
    cung_bien,
    do_lech,
    doc_vung,
    ghi_duoc,
    khac_xe,
    khung_tu_tep,
    mo_nguon,
    phan_chung,
    trong_vung,
)
from so_xe import HUONG, THU_MUC, SoXe


CONF_MOI = 0.35
GIAY_CHAY, LECH_CHAY = 2.0, 1.0  # xe vừa mất dấu chưa lâu thì cho phép đã chạy thêm tới một bề rộng xe
DI_MIN = 0.2  # xe hiện ra ở giữa thì phải đi thêm ít nhất chừng này quãng A-B mới tính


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
    hop: tuple[float, ...] = ()
    anh: np.ndarray | None = None
    dau: float = 0.0  # vị trí lúc mới thấy, 0 là vạch A, 1 là vạch B
    tu_a: bool = True  # thấy xe đi từ phía A tới
    giua: bool = False
    nghi: bool = False


class Cong:
    """Mỗi xe đi từ phía A sang phía B là một lượt.

    Xe hay dừng ngay giữa hai vạch để lấy vé, bị người đứng che thì ByteTrack cho số khác. Nên xe hiện ra ở giữa
    phải dò lại trong các xe vừa mất dấu trước, còn xe mất dấu hẳn thì vẫn ghi một dòng để người trực xem.
    """

    def __init__(self, truc, a, b, huong, vung=(0, 0, 1, 1)):
        if truc not in ("x", "y") or huong not in HUONG or not (0 <= a <= 1 and 0 <= b <= 1 and a != b):
            raise ValueError("Vạch A và B phải khác nhau, thuộc [0,1]")
        self.truc, self.a, self.b = truc, a, b
        self.huong, self.vung = huong, vung
        self.tracker = BYTETracker(
            SimpleNamespace(
                track_high_thresh=0.25,
                track_low_thresh=0.1,
                new_track_thresh=CONF_MOI,
                track_buffer=20,
                match_thresh=0.8,
                fuse_score=True,
            )
        )
        self.ds = {}  # xe đang đi, chưa tới B
        self.qua = {}  # xe đã tính xong, hoặc đi từ phía B lại
        self.khoa = {}  # số ByteTrack đang gọi -> khóa trong hai bảng trên
        self.dem = 0
        self.lan_truoc = 0.0

    def vi_tri(self, hop, anh):
        """0 là vạch A, 1 là vạch B."""
        x, y, r, d = hop
        tam = (x + r) / (2 * anh.shape[1]) if self.truc == "x" else (y + d) / (2 * anh.shape[0])
        return (tam - self.a) / (self.b - self.a)

    def giong(self, t, luot, v, bien, xa):
        """Xe v có thể là xe của luot không. Trả về None, hoặc số càng nhỏ càng giống."""
        if any(khac_xe(luot.vet, b) for b in bien):
            return None
        lech = do_lech(luot.hop, v.hop)
        if t - luot.cuoi <= GIAY_GOP and any(cung_bien(luot.vet, b) for b in bien):
            return 0, lech
        cung_loai = (luot.vet.loai in TEN_HAI_BANH) == (ten_loai(v) in TEN_HAI_BANH)
        return (1, lech) if cung_loai and lech <= xa else None

    def tim_lai(self, t, v, bien, dang_co, vi_tri):
        """Xe vừa hiện ra có phải xe lúc nãy không. Trả về khóa hoặc None."""
        ds = []
        for nhom in (self.ds, self.qua):
            for k, luot in nhom.items():
                if k in dang_co:
                    continue
                xa = LECH_CHAY if nhom is self.ds and t - luot.cuoi <= GIAY_CHAY else LECH_DAU
                if vi_tri <= 0 and luot.giua:
                    xa = -1  # tới vạch A mà gần xe vừa mất dấu ở giữa thì là xe đi sau, trừ khi cùng biển số
                diem = self.giong(t, luot, v, bien, xa)
                if diem is not None:
                    ds.append((diem, k))
        return min(ds)[1] if ds else None

    def dat_ten(self, t, anh, xe, bien, theo):
        """Gán khóa cho từng xe trong khung hình. theo là các xe ByteTrack nối được, dạng (số, thứ tự trong xe).

        ByteTrack chỉ so hộp xe của hai khung liền nhau nên có hai chỗ phải tự lo: xe chạy nhanh hoặc máy chậm thì
        hai hộp không chạm nhau, nối không được; còn xe sau dừng đúng chỗ xe trước thì có khi bị gọi bằng số của xe trước.
        """
        kq, cho = [], []
        for so, i in theo:
            v, k = xe[i], self.khoa.get(so)
            luot = self.ds.get(k) or self.qua.get(k)
            cua_xe = [b for b in bien if b["xe"] is v]
            if luot is not None and (luot.cuoi >= self.lan_truoc or self.giong(t, luot, v, cua_xe, LECH_CHAY)):
                kq.append((k, v, cua_xe))
            else:
                cho.append((so, v, cua_xe))
        thay = [xe[i] for _, i in theo]
        for v in sorted(xe, key=lambda v: -v.conf):
            if v.conf >= CONF_MOI and not any(v is w or phan_chung(v.hop, w.hop) > 0.5 or phan_chung(w.hop, v.hop) > 0.5 for w in thay):
                thay.append(v)
                cho.append((None, v, [b for b in bien if b["xe"] is v]))
        for so, v, cua_xe in cho:
            k = self.tim_lai(t, v, cua_xe, {k for k, *_ in kq}, self.vi_tri(v.hop, anh))
            if k is None:
                self.dem += 1
                k = self.dem
            if so is not None:
                self.khoa[so] = k
            kq.append((k, v, cua_xe))
        return kq

    def ket_qua(self, t, k, luot, chac):
        canh, bien_so = (luot.vet.ro_nhat or (0, luot.anh, cat(luot.anh, luot.hop)))[1:]
        e = {"giay": t, "id": k, "huong": self.huong, "bien": luot.vet.chu, "chac": chac, "loai": luot.vet.loai}
        return e, mau_xe(luot.anh, luot.hop), canh, bien_so

    def cap_nhat(self, t, anh, vat, bien):
        self.qua = {k: v for k, v in self.qua.items() if t - v.cuoi <= GIAY_DAU}
        for k, luot in list(self.ds.items()):
            if t - luot.cuoi > GIAY_GOP:
                del self.ds[k]
                if luot.tu_a and luot.giua:  # có thể đã vào hẳn mà camera không thấy
                    self.qua[k] = luot
                    yield self.ket_qua(luot.cuoi, k, luot, False)
        if anh is None:
            self.khoa.clear()  # nối lại thì ByteTrack đánh số từ đầu
            self.tracker.reset()
            return
        xe = [v for v in vat if v.lop in XE | XE_DAP and trong_vung(v.hop, self.vung, anh)]
        hop = np.array([[*v.hop, v.conf, v.lop] for v in xe], np.float32).reshape(-1, 6)
        theo = [(int(row[4]), int(row[-1])) for row in self.tracker.update(Boxes(hop, anh.shape[:2]))]
        cac_xe = self.dat_ten(t, anh, xe, bien, theo)
        self.lan_truoc = t
        for k, v, ds in cac_xe:
            vi_tri = self.vi_tri(v.hop, anh)
            if vi_tri <= 0:
                self.qua.pop(k, None)
                if k not in self.ds or self.ds[k].giua or not self.ds[k].tu_a:
                    self.ds[k] = Luot(VetBien(v.hop, t, t, loai=ten_loai(v)), t)
            elif k in self.qua:
                self.qua[k].cuoi, self.qua[k].hop = t, v.hop
                continue
            elif k not in self.ds:
                (self.ds if vi_tri < 1 else self.qua)[k] = Luot(VetBien(v.hop, t, t, loai=ten_loai(v)), t, v.hop, anh, vi_tri, tu_a=False)
                if vi_tri >= 1:
                    continue
            luot = self.ds[k]
            luot.cuoi, luot.hop, luot.anh = t, v.hop, anh
            vet = luot.vet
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
                self.qua[k] = self.ds.pop(k)
                if not luot.tu_a and vi_tri - luot.dau < DI_MIN:
                    continue  # xe đậu ngay vạch B, hộp rung qua rung lại
                # Bỏ qua giữa hai vạch do thiếu khung, hoặc không thấy lúc qua A, thì yêu cầu kiểm tra.
                yield self.ket_qua(t, k, luot, ghi_duoc(vet) and luot.tu_a and luot.giua and not luot.nghi)


def chay(may, cong, khung, so=None):
    for t, anh in khung:
        bat_dau = time.perf_counter()
        vat, bien = may(anh) if anh is not None else ([], [])
        ds = []
        for e, mau, canh, cat_bien in cong.cap_nhat(t, anh, vat, bien):
            if so is not None:
                ma, ly_do = so.ghi_cong(e["huong"], e["bien"], e["chac"], e["loai"], mau, datetime.now() - timedelta(seconds=t - e["giay"]))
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
