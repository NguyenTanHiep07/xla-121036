"""Nhận diện biển số trên video hoặc camera: theo từng biển qua các khung hình rồi bỏ phiếu chữ đọc được.

Chạy trên tệp video:
    python nhan_bien_video.py xe.mp4 --model ket_qua/tim_bien/weights/best.pt --model-doc ket_qua/doc_bien/doc_bien.pt

Chạy với camera cổng thì thay xe.mp4 bằng rtsp://... (hoặc 0 là webcam) và thêm --huong vao hay --huong ra.
Xe qua cổng được ghi vào sổ (so_xe.py), bấm Ctrl+C để dừng.
"""

from __future__ import annotations

import argparse
import os
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics.utils import torch_utils

from doc_bien import cho_excel, dung_dang, giai_ma, khoang_cach
from nhan_bien import cau_hinh, tuy_chon, CONF_CHU, XE, XE_DAP, NhanBien, VatThe, cat, chua_tam, dien_tich, ten_loai, ve
from so_xe import HUONG, THU_MUC, SoXe

SO_LAN_MIN = 2  # biển chỉ hiện ở một khung thì dễ là báo nhầm
KHAC_CHU = 3  # hai lần đọc đều chắc mà khác từ 3 ký tự thì là hai xe khác nhau
GIAY_MAT = 1.0  # quá lâu không thấy lại thì coi là biển khác
GIAY_CHAM = 5.0  # nếu chỉ vì máy xử lý chậm (biển vẫn có ở khung liền trước) thì chờ lâu hơn
GIAY_NOI = 10  # chờ camera trả lời lúc nối
GIAY_CHO = 4  # camera treo, không gửi hình mà cũng không ngắt. OpenCV thử đọc ba lần nên thực tế chờ khoảng 12 giây
CONF_XE_QUA = 0.4  # xe phải rõ cỡ này mới ghi là xe không thấy biển
CAO_XE_QUA = 0.35  # và cao ít nhất chừng này so với khung hình, để không ghi xe chạy ngoài đường
HAI_BANH = {1, 3}  # xe đạp, xe máy
TEN_HAI_BANH = {"xe dap", "xe may", "xe may dien"}
GIAY_GOP = 30.0  # cùng biển số nhưng cách nhau lâu hơn thì là lượt khác, như xe vào rồi ra
GIAY_DAU = 600.0  # riêng xe đứng nguyên một chỗ, bị người hay xe khác che, thì chờ lâu hơn
LECH_DAU = 0.5  # hiện lại lệch chưa tới nửa bề rộng hộp thì coi là vẫn đứng chỗ cũ
GIAY_DUNG = 10.0  # xe dừng ở cổng mà vẫn đọc chưa chắc thì ghi luôn cho người trực xem, đọc rõ hơn thì sửa lại dòng đó
SO_NHO = 200  # xe đậu cả ngày trước camera thì chỉ nhớ chừng này lần đọc gần nhất


@dataclass(eq=False)
class VetBien:
    dau: tuple[float, float, float, float]
    tu: float
    den: float
    hop: tuple[float, float, float, float] = (0, 0, 0, 0)
    so_lan: int = 0
    loai: str = ""
    ro_nhat: tuple[float, np.ndarray, np.ndarray] | None = None  # điểm, ảnh toàn cảnh, ảnh biển
    ma: int | None = None  # số dòng trong sổ xe
    da_chac: bool = False  # dòng đó đã ghi là đọc chắc
    co_san: bool = False  # xe đứng sẵn từ trước khi mở chương trình, sổ đã có rồi
    so_bien: int = 0  # số khung thấy biển trên xe, chỉ dùng khi theo dõi cả chiếc xe
    ro: Counter = field(default_factory=Counter)
    phieu: Counter = field(default_factory=Counter)
    tong: np.ndarray | float = 0.0  # điểm cộng dồn của từng ký tự ở từng ô
    conf: dict[str, list[float]] = field(default_factory=dict)
    luc: list[float] = field(default_factory=list)  # giây của các khung hình có biển này

    def them(self, bien: dict, giay: float) -> None:
        self.hop, self.den = bien["hop"], giay
        self.so_lan += 1
        self.luc.append(giay)
        del self.luc[:-SO_NHO]
        if bien["chu"]:
            q = bien.get("chat_luong", 1.0)
            if bien["chac"] and bien["conf_chu"] >= CONF_CHU and q >= 0.5:
                self.ro[bien["chu"]] += 1
            self.phieu[bien["chu"]] += q * bien["conf_chu"] ** 2
            self.tong = self.tong + q * bien["conf_chu"] * np.log(bien["bang"] + 1e-3)
            conf = self.conf.setdefault(bien["chu"], [])
            conf.append(bien["conf_chu"])
            del conf[:-SO_NHO]

    def giu_anh(self, bien: dict, anh: np.ndarray, diem: float) -> None:
        """Nhớ khung hình có điểm cao nhất để lưu vào sổ."""
        if self.ro_nhat is None or diem > self.ro_nhat[0]:
            self.ro_nhat = (diem, anh, cat(anh, bien["hop"]))

    @property
    def chu(self) -> str:
        """Chọn từng ký tự theo điểm của mọi khung hình, khung nào đọc rõ thì tính nhiều hơn.

        Khung này lóa mất số đầu, khung kia nhòe số cuối thì ghép lại vẫn ra đủ biển.
        """
        return giai_ma(self.tong.argmax(1)) if self.phieu else ""

    @property
    def chac(self) -> bool:
        chu = self.chu
        if not chu or self.phieu[chu] <= 0.5 * self.phieu.total() or not dung_dang(chu):
            return False
        # Đọc nhiều lần thì kiểu gì cũng có lần điểm cao, nên lấy trung bình nửa tốt nhất chứ không lấy lần cao nhất.
        conf = sorted(self.conf[chu], reverse=True)
        return float(np.mean(conf[: (len(conf) + 1) // 2])) >= CONF_CHU


def ghi_duoc(vet: VetBien) -> bool:
    """Đủ để báo chắc vào sổ. Đọc rõ nhưng mới thấy ở một khung thì vẫn cần người xem lại."""
    return vet.chac and vet.ro[vet.chu] >= SO_LAN_MIN


def khac_xe(vet: VetBien, bien: dict) -> bool:
    return vet.chac and bien["chac"] and khoang_cach(vet.chu, bien["chu"]) >= KHAC_CHU


def cung_bien(vet: VetBien, bien: dict) -> bool:
    return bien["chac"] and vet.chac and vet.chu == bien["chu"]


def do_lech(a, b) -> float:
    """Khoảng cách hai tâm, tính theo bề rộng biển lớn hơn."""
    dx, dy = (a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2
    return (dx * dx + dy * dy) ** 0.5 / max(a[2] - a[0], b[2] - b[0], 1e-6)


def cho_cu(cu: VetBien, vet: VetBien) -> bool:
    """Xe đứng yên bị che một lúc rồi hiện lại đúng chỗ cũ."""
    return 0 < vet.tu - cu.den <= GIAY_DAU and do_lech(cu.hop, vet.dau) <= LECH_DAU


def di_tiep(cu: VetBien, vet: VetBien) -> bool:
    """Xe đang chạy thì mất dấu, vài giây sau hiện ra ở phía trước. Xe khác tới sau thì phải hiện ra từ phía sau."""
    (x0, y0), (x1, y1), (x2, y2) = (((h[0] + h[2]) / 2, (h[1] + h[3]) / 2) for h in (cu.dau, cu.hop, vet.dau))
    return 0 < vet.tu - cu.den <= GIAY_CHAM and (x1 - x0) * (x2 - x1) + (y1 - y0) * (y2 - y1) > 0


def phan_chung(nho, to) -> float:
    """Phần của hộp nho nằm trong hộp to."""
    giao = (max(nho[0], to[0]), max(nho[1], to[1]), min(nho[2], to[2]), min(nho[3], to[3]))
    return dien_tich(giao) / max(dien_tich(nho), 1e-6)


class TheoDoi:
    def __init__(self, lech_max: float = 1.5):
        self.lech_max = lech_max
        self.vet: list[VetBien] = []
        self.xong: list[VetBien] = []  # xe đã đi khỏi khung hình
        self.lan_truoc = 0.0

    def cap_nhat(self, bien: list[dict], giay: float) -> list[VetBien]:
        """Ghép từng biển vào vết gần nhất, trả về vết tương ứng của mỗi biển."""
        # Máy chậm thì hai khung liền nhau cũng có thể cách nhau quá GIAY_MAT.
        con, het = [], []
        for v in self.vet:
            (con if giay - v.den <= (GIAY_CHAM if v.den >= self.lan_truoc else GIAY_MAT) else het).append(v)
        self.vet = list(con)
        self.xong += het
        self.lan_truoc = giay
        cap = sorted(
            ((not cung_bien(v, b), do_lech(v.hop, b["hop"]), i, j) for i, v in enumerate(con) for j, b in enumerate(bien) if not khac_xe(v, b)),
            key=lambda c: c[:2],
        )
        vet_cua: dict[int, VetBien] = {}
        da_dung = set()
        for khac_bien, lech, i, j in cap:  # cùng biển số thì dù chạy nhanh, cách xa vẫn là một xe
            if (not khac_bien or lech <= self.lech_max) and i not in da_dung and j not in vet_cua:
                vet_cua[j] = con[i]
                da_dung.add(i)
        for j, b in enumerate(bien):
            if j not in vet_cua:
                vet_cua[j] = VetBien(b["hop"], giay, giay)
                self.vet.append(vet_cua[j])
            vet_cua[j].them(b, giay)
        return [vet_cua[j] for j in range(len(bien))]

    def lay_xong(self) -> list[VetBien]:
        """Các vết đã xong kể từ lần gọi trước. Camera chạy cả ngày nên không giữ lại mãi."""
        xong, self.xong = [v for v in self.xong if v.so_lan >= SO_LAN_MIN or v.chac], []
        return xong

    def ket_qua(self) -> pd.DataFrame:
        """Mỗi lượt xe một dòng. Vết bị đứt nhưng đọc ra cùng một biển số thì gộp lại."""
        luot: list[dict] = []
        cuoi: dict[str, tuple[dict, VetBien]] = {}
        for v in sorted(self.xong + self.vet, key=lambda v: v.tu):
            if v.so_lan < SO_LAN_MIN:
                continue
            d, cu = cuoi.get(v.chu, (None, None)) if v.chu else (None, None)
            if d is None or v.tu <= d["den_giay"] or v.tu - d["den_giay"] > GIAY_GOP and not cho_cu(cu, v):
                d = {"chu": v.chu, "chac": False, "so_lan": 0, "tu_giay": v.tu, "den_giay": v.den}
                luot.append(d)
            cuoi[v.chu] = d, v
            d["chac"] |= ghi_duoc(v)
            d["so_lan"] += v.so_lan
            d["den_giay"] = max(d["den_giay"], v.den)
        return pd.DataFrame(luot, columns=["chu", "chac", "so_lan", "tu_giay", "den_giay"]).round(2)


class GhiSo:
    """Ghi xe qua cổng vào sổ: xe đọc chắc thì ghi ngay, xe chưa chắc thì đợi nó đi khỏi hoặc dừng lại một lúc mới ghi."""

    def __init__(self, so: SoXe, huong: str):
        self.so, self.huong = so, huong
        self.gan_day: list[VetBien] = []
        self.khong_bien: list[VetBien] = []  # xe vừa ghi mà không thấy biển
        self.mo_luc: float | None = None  # giây của khung hình đầu tiên

    @staticmethod
    def cung_luot(cu: VetBien, vet: VetBien) -> bool:
        """Xe đứng ở cổng bị che một lúc thì vết đứt làm đôi, nhưng vẫn là một lượt."""
        # Hai biển cùng có mặt trong một khung hình thì chắc chắn là hai xe.
        if not vet.chu or not cu.chu or not set(cu.luc).isdisjoint(vet.luc):
            return False
        gan = vet.tu - cu.den <= GIAY_GOP
        if cu.chu == vet.chu:
            return gan or cho_cu(cu, vet)  # đang chạy mà mất dấu thì lúc thấy lại đã ở chỗ khác
        if vet.tu <= cu.den or (cu.loai in TEN_HAI_BANH) != (vet.loai in TEN_HAI_BANH) or not (gan and do_lech(cu.hop, vet.dau) <= 1.5 or cho_cu(cu, vet)):
            return False
        return not (cu.chac and vet.chac) and khoang_cach(cu.chu, vet.chu) == 1

    def da_ghi_khong_bien(self, vet: VetBien) -> VetBien | None:
        """Xe này lúc nãy bị che biển nên đã ghi một dòng trống, giờ mới thấy biển."""
        for x in self.khong_bien:
            if 0 <= vet.tu - x.den <= GIAY_GOP and chua_tam(x.hop, vet.dau, 0.1) and (x.loai in TEN_HAI_BANH) == (vet.loai in TEN_HAI_BANH):
                return x
        return None

    def da_co_san(self, vet: VetBien) -> int | None:
        """Xe đứng sẵn trong khung hình lúc mở chương trình, mà lần cuối trong sổ cũng đi hướng này."""
        if vet.tu != self.mo_luc or not vet.chac:
            return None
        cuoi = self.so.lan_cuoi(vet.chu, datetime.now() - timedelta(days=1))
        return cuoi[0] if cuoi and cuoi[1] == self.huong else None

    def ghi(self, vet: VetBien, giay: float) -> bool:
        """Thêm dòng mới hoặc sửa dòng đã ghi của lượt này. Trả về True nếu có điều mới cần báo."""
        if vet.co_san:
            return False
        self.gan_day = [v for v in self.gan_day if giay - v.den <= GIAY_DAU + GIAY_CHAM]
        cu = next((v for v in reversed(self.gan_day) if vet.ma is None and self.cung_luot(v, vet)), None)
        if cu is not None and vet.tu - cu.den > GIAY_GOP:
            cuoi = self.so.lan_cuoi(cu.chu, datetime.now() - timedelta(days=1))
            if cuoi and cuoi[1] != self.huong:  # trong lúc đó xe đã qua cổng kia
                cu = None
        if cu is not None:
            self.gan_day.remove(cu)
            vet.ro.update(cu.ro)
            vet.ma, vet.da_chac, vet.co_san = cu.ma, cu.da_chac, cu.co_san
            vet.phieu, vet.so_lan = cu.phieu + vet.phieu, cu.so_lan + vet.so_lan
            vet.tong = cu.tong + vet.tong
            vet.luc = sorted({*cu.luc, *vet.luc})[-SO_NHO:]
            if cu.den > vet.den:
                vet.hop, vet.den = cu.hop, cu.den
            for chu, conf in cu.conf.items():
                vet.conf[chu] = conf + vet.conf.get(chu, [])
            if cu.ro_nhat[0] >= vet.ro_nhat[0]:
                vet.ro_nhat = cu.ro_nhat
        elif vet.ma is None and (ma := self.da_co_san(vet)) is not None:
            vet.ma, vet.co_san = ma, True
        elif vet.ma is None and (x := self.da_ghi_khong_bien(vet)) is not None:
            self.khong_bien.remove(x)
            vet.ma = x.ma
        if vet.co_san:
            vet.ro_nhat = (float("inf"), None, None)
            if vet not in self.gan_day:
                self.gan_day.append(vet)
            return False
        moi = vet.ma is None
        if moi:
            vet.ma = self.so.them(self.huong, vet.chu, ghi_duoc(vet), vet.loai, datetime.now() - timedelta(seconds=giay - vet.tu))
        else:
            self.so.doc_lai(vet.ma, vet.chu, ghi_duoc(vet), vet.loai)
        diem, anh, anh_bien = vet.ro_nhat
        if anh is not None:
            self.so.luu_anh(vet.ma, anh, anh_bien)
            vet.ro_nhat = (diem, None, None)  # đã ghi ra đĩa thì khỏi giữ trong bộ nhớ
        if vet not in self.gan_day:
            self.gan_day.append(vet)
        moi |= ghi_duoc(vet) and not vet.da_chac
        vet.da_chac |= ghi_duoc(vet)
        return moi

    def ghi_khong_bien(self, xe: VetBien, giay: float) -> bool:
        """Xe đi qua mà không thấy biển (xe đạp, xe bị che biển, biển bị bỏ sót): vẫn ghi một dòng kèm ảnh."""
        dai = [(h[3] - h[1]) for h in (xe.dau, xe.hop)]
        dung_yen = do_lech(xe.dau, xe.hop) < 0.3 and min(dai) > 0.77 * max(dai)
        if xe.so_bien >= SO_LAN_MIN or dung_yen:
            return False
        for v in self.gan_day:  # vết của xe bị đứt, đoạn kia đã thấy biển
            if (v.loai in TEN_HAI_BANH) != (xe.loai in TEN_HAI_BANH):
                continue
            sau = 0 <= xe.tu - v.den <= GIAY_GOP and chua_tam(xe.dau, v.hop, 0.1)
            truoc = 0 <= v.tu - xe.den <= GIAY_CHAM and chua_tam(xe.hop, v.dau, 0.1)
            cung_luc = v.tu < xe.den and xe.tu < v.den and (chua_tam(xe.dau, v.hop, 0.3) or chua_tam(xe.hop, v.hop, 0.3))
            if sau or truoc or cung_luc:
                return False
        self.khong_bien = [v for v in self.khong_bien if giay - v.den <= GIAY_DAU + GIAY_CHAM]
        for v in self.khong_bien:
            if (v.loai in TEN_HAI_BANH) == (xe.loai in TEN_HAI_BANH) and (cho_cu(v, xe) or di_tiep(v, xe)):
                v.hop, v.den = xe.hop, xe.den  # vẫn chiếc lúc nãy, vừa bị che
                return False
        xe.ma = self.so.them(self.huong, "", False, xe.loai, datetime.now() - timedelta(seconds=giay - xe.tu))
        self.so.luu_anh(xe.ma, *xe.ro_nhat[1:])
        xe.ro_nhat = (xe.ro_nhat[0], None, None)
        self.khong_bien.append(xe)
        return True

    def loi_nhan(self, vet: VetBien) -> str:
        dong = f"{datetime.now():%H:%M:%S}  {self.huong:3}  "
        if not vet.chu:
            return dong + f"{vet.loai} không có biển hoặc không đọc được, xem ảnh trong sổ"
        if not ghi_duoc(vet):
            return dong + f"{vet.chu}  chưa chắc, xem lại ảnh trong sổ"
        truoc = self.so.lan_truoc(vet.ma)
        if self.huong == "ra":
            return dong + vet.chu + (f"  vào lúc {truoc[1]}" if truoc and truoc[0] == "vao" else "  không thấy lúc vào")
        return dong + vet.chu + ("  chưa thấy ra lần trước" if truoc and truoc[0] == "vao" else "")


def xe_qua_cong(vat_the: list[VatThe], bien: list[dict], cao_anh: int) -> list[dict]:
    """Các xe ở gần camera, viết dưới dạng như biển số để dùng chung TheoDoi. bien chỉ gồm biển đã được nhận."""
    xe = [v for v in vat_the if v.lop in XE | XE_DAP and v.conf >= CONF_XE_QUA and v.hop[3] - v.hop[1] >= CAO_XE_QUA * cao_anh]
    giu: list[VatThe] = []
    for v in sorted(xe, key=lambda v: -dien_tich(v.hop)):
        # Khung chỉ ôm một phần xe thì bỏ. Xe máy đứng trước ô tô thì vẫn là xe riêng.
        if not any((v.lop in HAI_BANH) == (g.lop in HAI_BANH) and phan_chung(v.hop, g.hop) > 0.7 for g in giu):
            giu.append(v)
    return [
        # Biển đọc chắc thì thấy một khung cũng đủ.
        {"hop": v.hop, "chu": "", "conf_chu": v.conf, "chac": False, "xe": v,
         "so_bien": max((1 + b["chac"] for b in bien if chua_tam(v.hop, b["hop"])), default=0)}
        for v in giu
    ]


def doc_vung(chu: str) -> tuple[float, ...]:
    vung = tuple(float(v) for v in chu.split(","))
    if len(vung) != 4 or not (0 <= vung[0] < vung[2] <= 1 and 0 <= vung[1] < vung[3] <= 1):
        raise argparse.ArgumentTypeError("cần bốn số từ 0 đến 1: trái,trên,phải,dưới")
    return vung


def trong_vung(hop, vung, anh: np.ndarray) -> bool:
    """Tâm hộp có nằm trong vùng cổng không, vùng tính theo tỉ lệ khung hình."""
    cao, rong = anh.shape[:2]
    return chua_tam((vung[0] * rong, vung[1] * cao, vung[2] * rong, vung[3] * cao), hop)


def mo_nguon(nguon: int | str) -> cv2.VideoCapture:
    if isinstance(nguon, str) and "://" in nguon:
        # Mặc định OpenCV chờ tới 30 giây.
        cho = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, GIAY_NOI * 1000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, GIAY_CHO * 1000]
        return cv2.VideoCapture(nguon, cv2.CAP_FFMPEG, cho)
    return cv2.VideoCapture(nguon)


class Camera:
    """Luôn đưa khung mới nhất. Máy xử lý chậm hơn camera thì bỏ khung cũ, không để hình bị trễ dần."""

    def __init__(self, nguon: int | str, vao: cv2.VideoCapture):
        self.nguon, self.vao = nguon, vao
        self.anh = None
        self.khoa = threading.Condition()
        threading.Thread(target=self._doc, daemon=True).start()

    def _doc(self) -> None:
        mat = False
        while True:
            try:
                co, anh = self.vao.read()
            except cv2.error:  # khung hình hỏng, coi như mất tín hiệu để nối lại
                co, anh = False, None
            if not co:
                if not mat:
                    print("Mất tín hiệu camera, đang nối lại...", flush=True)
                mat = True
                self.vao.release()
                time.sleep(3)
                self.vao = mo_nguon(self.nguon)
                continue
            if mat:
                print("Đã nối lại camera.", flush=True)
                mat = False
            with self.khoa:
                self.anh = anh
                self.khoa.notify()

    def cac_khung(self):
        """Trả về (giây, khung hình), khung là None nếu camera đang mất hình."""
        dau = time.monotonic()
        while True:
            with self.khoa:
                # Chờ tối đa một giây, để Ctrl+C trên Windows vẫn có tác dụng và mất hình thì xe cuối cùng vẫn được ghi.
                if self.anh is None:
                    self.khoa.wait(1)
                anh, self.anh = self.anh, None
            yield time.monotonic() - dau, anh


def khung_tu_tep(vao: cv2.VideoCapture, fps: float, buoc: int):
    i = 0
    while vao.grab():
        if i % buoc == 0:
            co, anh = vao.retrieve()
            if co:
                yield i / fps, anh
        i += 1


def chay_tep(may: NhanBien, tep: Path, buoc: int, ra: Path) -> None:
    vao = mo_nguon(str(tep))
    if not vao.isOpened():
        raise SystemExit(f"Không mở được {tep}")
    fps = vao.get(cv2.CAP_PROP_FPS) or 25.0
    theo_doi = TheoDoi()
    ra.mkdir(parents=True, exist_ok=True)
    ghi = None
    try:
        for giay, anh in khung_tu_tep(vao, fps, buoc):
            vat_the, bien = may(anh)
            nhan = [b for b in bien if b["xe"]]
            for b, vet in zip(nhan, theo_doi.cap_nhat(nhan, giay)):
                b["chu"], b["chac"] = vet.chu, ghi_duoc(vet)
            hinh = ve(anh, vat_the, bien)
            if ghi is None:
                ghi = cv2.VideoWriter(str(ra / f"{tep.stem}_kq.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps / buoc, hinh.shape[1::-1])
            ghi.write(hinh)
    except KeyboardInterrupt:
        print("Đã dừng.")
    if ghi is None:
        raise SystemExit(f"{tep} không có khung hình nào")
    ghi.release()
    bang = theo_doi.ket_qua()
    bang.assign(chu=bang["chu"].map(cho_excel)).to_csv(ra / f"{tep.stem}_bien.csv", index=False, encoding="utf-8-sig")
    print(bang.to_string(index=False) if len(bang) else "Không có biển số nào gắn trên xe.")
    print(f"Đã ghi {ra}")


def chay_camera(may: NhanBien, nguon: int | str, huong: str, so: SoXe, giu_ngay: int = 0, vung=(0, 0, 1, 1)) -> None:
    vao = mo_nguon(nguon)
    if not vao.isOpened():
        raise SystemExit("Không mở được camera, xem lại địa chỉ, mật khẩu và dây mạng.")
    theo_bien, theo_xe, ghi = TheoDoi(), TheoDoi(lech_max=1.0), GhiSo(so, huong)
    ngay_don = None
    giay = 0.0

    def ket_thuc(ds_bien: list[VetBien], ds_xe: list[VetBien]) -> None:
        for vet in ds_bien:
            if ghi.ghi(vet, giay):
                print(ghi.loi_nhan(vet), flush=True)
        for vet in ds_xe:
            if ghi.ghi_khong_bien(vet, giay):
                print(ghi.loi_nhan(vet), flush=True)

    print(f"Đang xem camera, ghi xe {'vào' if huong == 'vao' else 'ra'} ở {so.thu_muc}", flush=True)
    try:
        for giay, anh in Camera(nguon, vao).cac_khung():
            if ghi.mo_luc is None and anh is not None:
                ghi.mo_luc = giay
            vat_the, bien = may(anh) if anh is not None else ([], [])
            nhan = [b for b in bien if b["xe"] and trong_vung(b["hop"], vung, anh)]
            for b, vet in zip(nhan, theo_bien.cap_nhat(nhan, giay)):
                vet.loai = ten_loai(b["xe"], b)
                vet.giu_anh(b, anh, b["conf_chu"] * b.get("chat_luong", 1.0))
                dung_lau = vet.ma is None and vet.so_lan >= SO_LAN_MIN and giay - vet.tu >= GIAY_DUNG
                if (dung_lau or ghi_duoc(vet) and not vet.da_chac) and ghi.ghi(vet, giay):
                    print(ghi.loi_nhan(vet), flush=True)
            xe = xe_qua_cong(vat_the, nhan, len(anh)) if anh is not None else []
            xe = [x for x in xe if trong_vung(x["hop"], vung, anh)]
            for x, vet in zip(xe, theo_xe.cap_nhat(xe, giay)):
                vet.loai = ten_loai(x["xe"])
                vet.so_bien += x["so_bien"]
                x1, y1, x2, y2 = x["hop"]
                vet.giu_anh(x, anh, (x2 - x1) * (y2 - y1))  # lúc mới ló vào khung thì hộp còn nhỏ
            ket_thuc(theo_bien.lay_xong(), theo_xe.lay_xong())
            if giu_ngay and ngay_don != datetime.now().date():
                ngay_don = datetime.now().date()
                so.xoa_anh_cu(giu_ngay)
    except KeyboardInterrupt:
        print("Đã dừng.")
    theo_bien.cap_nhat([], giay + 2 * GIAY_CHAM)
    theo_xe.cap_nhat([], giay + 2 * GIAY_CHAM)
    ket_thuc(theo_bien.lay_xong(), theo_xe.lay_xong())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", help="tệp video, số thứ tự webcam, địa chỉ rtsp://, http:// của camera, hoặc ENV để lấy địa chỉ từ biến CAMERA_URL")
    ap.add_argument("--model", type=Path, required=True, help="mô hình tìm biển đã train")
    ap.add_argument("--model-doc", type=Path, required=True, help="mô hình đọc chữ đã train")
    ap.add_argument("--model-nen", type=Path)
    ap.add_argument("--model-xe", default="yolo26m.pt")
    ap.add_argument("--buoc", type=int, default=3, help="với tệp video, xử lý một khung trong mỗi BUOC khung")
    ap.add_argument("--huong", choices=HUONG, default="vao", help="với camera, đây là cổng vào hay cổng ra")
    ap.add_argument("--vung", type=doc_vung, default=(0, 0, 1, 1), metavar="TRÁI,TRÊN,PHẢI,DƯỚI",
                    help="với camera, chỉ ghi xe trong vùng này của khung hình, ví dụ 0.2,0.3,0.9,1 để bỏ xe đang đậu phía sau")
    ap.add_argument("--so", type=Path, default=THU_MUC, help="với camera, thư mục sổ xe, hai cổng phải dùng chung")
    ap.add_argument("--giu-ngay", type=int, default=0, help="với camera, xóa ảnh trong sổ cũ hơn số ngày này, 0 là giữ hết")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--luong", type=int, help="số luồng CPU được dùng. Chạy hai cổng trên máy 4 nhân thì đặt 2 cho mỗi cổng, không thì giành nhau rất chậm")
    ap.add_argument("--ra", type=Path, default=Path("ket_qua/video"), help="với tệp video, nơi ghi kết quả")
    tuy_chon(ap)
    args = ap.parse_args()
    if args.buoc < 1 or args.giu_ngay < 0 or (args.luong is not None and args.luong < 1):
        raise SystemExit("--buoc và --luong phải từ 1 trở lên, --giu-ngay không được âm.")

    nguon = os.environ.get("CAMERA_URL", "") if args.video == "ENV" else args.video
    if not Path(nguon).is_file() and not (nguon.isdigit() or nguon.startswith(("rtsp://", "http://", "https://"))):
        raise SystemExit("Không thấy tệp video hoặc địa chỉ camera hợp lệ.")

    if args.luong:
        torch_utils.NUM_THREADS = args.luong  # Ultralytics tự đặt lại số luồng của torch theo biến này
    may = NhanBien(args.model, args.model_xe, args.imgsz, args.device, args.model_doc, args.model_nen)
    cau_hinh(may, args)
    if Path(nguon).is_file():
        chay_tep(may, Path(nguon), args.buoc, args.ra)
    else:
        chay_camera(may, int(nguon) if nguon.isdigit() else nguon, args.huong, SoXe(args.so), args.giu_ngay, args.vung)


if __name__ == "__main__":
    main()
