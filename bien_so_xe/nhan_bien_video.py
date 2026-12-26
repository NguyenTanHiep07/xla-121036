"""Nhận diện biển số trên video hoặc camera: theo từng biển qua các khung hình rồi bỏ phiếu chữ đọc được.

Chạy (thay xe.mp4 bằng 0 để dùng webcam, hoặc rtsp://... để dùng camera cổng, Ctrl+C để dừng):
    python nhan_bien_video.py xe.mp4 --model ket_qua/tim_bien/weights/best.pt --model-doc ket_qua/doc_bien/doc_bien.pt
"""

from __future__ import annotations

import argparse
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from doc_bien import dung_dang, khoang_cach
from nhan_bien import CONF_CHU, NhanBien, ve

SO_LAN_MIN = 2  # biển chỉ hiện ở một khung thì dễ là báo nhầm
KHAC_CHU = 3  # hai lần đọc đều chắc mà khác từ 3 ký tự thì là hai xe khác nhau
GIAY_MAT = 1.0  # quá lâu không thấy lại thì coi là biển khác
GIAY_CHAM = 5.0  # nếu chỉ vì máy xử lý chậm (biển vẫn có ở khung liền trước) thì chờ lâu hơn
GIAY_NOI = 10  # chờ camera trả lời lúc nối
GIAY_CHO = 4  # camera treo, không gửi hình mà cũng không ngắt. OpenCV thử đọc ba lần nên thực tế chờ khoảng 12 giây
GIAY_GOP = 30.0  # cùng biển số nhưng cách nhau lâu hơn thì là lượt khác, như xe vào rồi ra


@dataclass
class VetBien:
    hop: tuple[float, float, float, float]
    tu: float
    den: float
    so_lan: int = 0
    da_bao: bool = False
    phieu: Counter = field(default_factory=Counter)
    conf: dict[str, list[float]] = field(default_factory=dict)

    def them(self, bien: dict, giay: float) -> None:
        self.hop, self.den = bien["hop"], giay
        self.so_lan += 1
        if bien["chu"]:
            self.phieu[bien["chu"]] += bien["conf_chu"] ** 2
            self.conf.setdefault(bien["chu"], []).append(bien["conf_chu"])

    @property
    def chu(self) -> str:
        return self.phieu.most_common(1)[0][0] if self.phieu else ""

    @property
    def chac(self) -> bool:
        chu = self.chu
        if not chu or self.phieu[chu] <= 0.5 * self.phieu.total() or not dung_dang(chu):
            return False
        # Đọc nhiều lần thì kiểu gì cũng có lần điểm cao, nên lấy trung bình nửa tốt nhất chứ không lấy lần cao nhất.
        conf = sorted(self.conf[chu], reverse=True)
        return float(np.mean(conf[: (len(conf) + 1) // 2])) >= CONF_CHU


def khac_xe(vet: VetBien, bien: dict) -> bool:
    return vet.chac and bien["chac"] and khoang_cach(vet.chu, bien["chu"]) >= KHAC_CHU


def do_lech(a, b) -> float:
    """Khoảng cách hai tâm, tính theo bề rộng biển lớn hơn."""
    dx, dy = (a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2
    return (dx * dx + dy * dy) ** 0.5 / max(a[2] - a[0], b[2] - b[0], 1e-6)


class TheoDoi:
    def __init__(self, lech_max: float = 1.5):
        self.lech_max = lech_max
        self.vet: list[VetBien] = []
        self.lan_truoc = 0.0

    def cap_nhat(self, bien: list[dict], giay: float) -> list[VetBien]:
        """Ghép từng biển vào vết gần nhất, trả về vết tương ứng của mỗi biển."""
        # Máy chậm thì hai khung liền nhau cũng có thể cách nhau quá GIAY_MAT.
        con = [v for v in self.vet if giay - v.den <= (GIAY_CHAM if v.den >= self.lan_truoc else GIAY_MAT)]
        self.lan_truoc = giay
        cap = sorted(
            ((do_lech(v.hop, b["hop"]), i, j) for i, v in enumerate(con) for j, b in enumerate(bien) if not khac_xe(v, b)), key=lambda c: c[0]
        )
        vet_cua: dict[int, VetBien] = {}
        da_dung = set()
        for lech, i, j in cap:
            if lech <= self.lech_max and i not in da_dung and j not in vet_cua:
                vet_cua[j] = con[i]
                da_dung.add(i)
        for j, b in enumerate(bien):
            if j not in vet_cua:
                vet_cua[j] = VetBien(b["hop"], giay, giay)
                self.vet.append(vet_cua[j])
            vet_cua[j].them(b, giay)
        return [vet_cua[j] for j in range(len(bien))]

    def ket_qua(self) -> pd.DataFrame:
        """Mỗi lượt xe một dòng. Vết bị đứt nhưng đọc ra cùng một biển số thì gộp lại."""
        luot: list[dict] = []
        cuoi: dict[str, dict] = {}
        for v in self.vet:
            if v.so_lan < SO_LAN_MIN:
                continue
            d = cuoi.get(v.chu) if v.chu else None
            if d is None or v.tu - d["den_giay"] > GIAY_GOP:
                d = cuoi[v.chu] = {"chu": v.chu, "chac": False, "so_lan": 0, "tu_giay": v.tu, "den_giay": v.den}
                luot.append(d)
            d["chac"] |= v.chac
            d["so_lan"] += v.so_lan
            d["den_giay"] = max(d["den_giay"], v.den)
        return pd.DataFrame(luot, columns=["chu", "chac", "so_lan", "tu_giay", "den_giay"]).round(2)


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
            co, anh = self.vao.read()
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
        dau = time.monotonic()
        while True:
            with self.khoa:
                # Chờ từng giây một để Ctrl+C trên Windows vẫn có tác dụng.
                while self.anh is None:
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", help="tệp video, số thứ tự webcam hoặc địa chỉ rtsp://, http:// của camera")
    ap.add_argument("--model", type=Path, required=True, help="mô hình tìm biển đã train")
    ap.add_argument("--model-doc", type=Path, required=True, help="mô hình đọc chữ đã train")
    ap.add_argument("--model-nen", type=Path)
    ap.add_argument("--model-xe", default="yolo26m.pt")
    ap.add_argument("--buoc", type=int, default=3, help="với tệp video, xử lý một khung trong mỗi BUOC khung")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--ra", type=Path, default=Path("ket_qua/video"))
    args = ap.parse_args()
    if args.buoc < 1:
        raise SystemExit("--buoc phải từ 1 trở lên.")

    la_tep = Path(args.video).is_file()
    ten = Path(args.video).stem if la_tep else time.strftime("camera_%Y%m%d_%H%M%S")
    nguon = int(args.video) if not la_tep and args.video.isdigit() else args.video
    vao = mo_nguon(nguon)
    if not vao.isOpened():
        raise SystemExit(f"Không mở được {args.video}")
    fps = vao.get(cv2.CAP_PROP_FPS) or 25.0
    may = NhanBien(args.model, args.model_xe, args.imgsz, args.device, args.model_doc, args.model_nen)
    theo_doi = TheoDoi()
    args.ra.mkdir(parents=True, exist_ok=True)
    tep_ra, tep_bien = args.ra / f"{ten}_kq.mp4", args.ra / f"{ten}_bien.csv"
    ra = None
    so_khung = 0
    bao_luc: dict[str, float] = {}
    try:
        for giay, anh in khung_tu_tep(vao, fps, args.buoc) if la_tep else Camera(nguon, vao).cac_khung():
            so_khung += 1
            vat_the, bien = may(anh)
            nhan = [b for b in bien if b["xe"]]
            for b, vet in zip(nhan, theo_doi.cap_nhat(nhan, giay)):
                b["chu"], b["chac"] = vet.chu, vet.chac
                if vet.chac and vet.so_lan >= SO_LAN_MIN and not vet.da_bao:
                    vet.da_bao = True
                    # Vết bị đứt rồi nối lại thì vẫn là lượt xe đó, không báo lần nữa.
                    if giay - bao_luc.get(vet.chu, -GIAY_GOP - 1) > GIAY_GOP:
                        print(f"{giay:8.1f}s  {vet.chu}", flush=True)
                    bao_luc[vet.chu] = giay
                    theo_doi.ket_qua().to_csv(tep_bien, index=False, encoding="utf-8-sig")
            if la_tep:  # camera chạy cả ngày thì chỉ ghi bảng, không ghi hình
                hinh = ve(anh, vat_the, bien)
                if ra is None:
                    ra = cv2.VideoWriter(str(tep_ra), cv2.VideoWriter_fourcc(*"mp4v"), fps / args.buoc, hinh.shape[1::-1])
                ra.write(hinh)
    except KeyboardInterrupt:
        print("Đã dừng.")
    if so_khung == 0:
        raise SystemExit(f"{args.video} không có khung hình nào")
    if ra is not None:
        ra.release()
    bang = theo_doi.ket_qua()
    bang.to_csv(tep_bien, index=False, encoding="utf-8-sig")
    print(bang.to_string(index=False) if len(bang) else "Không có biển số nào gắn trên xe.")
    print(f"Đã ghi {tep_ra if la_tep else tep_bien}")


if __name__ == "__main__":
    main()
