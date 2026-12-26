"""Tìm xe trước, chỉ nhận những biển số nằm trên xe, rồi đọc chữ trên biển.

Chạy trên một ảnh hoặc cả thư mục:
    python nhan_bien.py anh.jpg --model ket_qua/tim_bien/weights/best.pt --model-doc ket_qua/doc_bien/doc_bien.pt

Bỏ --model-doc thì chỉ tìm, không đọc.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

from doc_bien import LE, dung_dang, nap
from du_lieu import DUOI_ANH

# Mã lớp COCO của mô hình tìm xe có sẵn.
XE = {2: "o to", 3: "xe may", 5: "xe buyt", 7: "xe tai"}
DO_VAT = {13: "bang ghe", 56: "ghe", 57: "ghe sofa", 59: "giuong", 60: "ban"}

# Các ngưỡng chọn trên tập val.
CONF_XE = 0.15
CONF_DO_VAT = 0.15
CONF_BIEN = 0.25
NOI_XE = 0.05  # nới khung xe mỗi phía 5% vì biển hay nằm sát mép
TI_LE_XE = 0.5  # biển chiếm quá nửa khung xe thì khung đó không phải là xe
TI_LE_DO_VAT = 0.8
# Soi lại vùng rộng gấp 3 lần biển: bàn ghế nhỏ đứng trước xe thường chỉ lộ ra khi phóng to.
VUNG_SOI = 3
CONF_DO_VAT_SOI = 0.2

CONF_CHU = 0.75  # ký tự kém chắc nhất dưới mức này thì đánh dấu là chưa chắc


@dataclass
class VatThe:
    lop: int
    conf: float
    hop: tuple[float, float, float, float]  # x1, y1, x2, y2


def dien_tich(h) -> float:
    return max(0.0, h[2] - h[0]) * max(0.0, h[3] - h[1])


def chua_tam(ngoai, trong, noi: float = 0.0) -> bool:
    x, y = (trong[0] + trong[2]) / 2, (trong[1] + trong[3]) / 2
    dx, dy = (ngoai[2] - ngoai[0]) * noi, (ngoai[3] - ngoai[1]) * noi
    return ngoai[0] - dx <= x <= ngoai[2] + dx and ngoai[1] - dy <= y <= ngoai[3] + dy


def nam_tren(do_vat: VatThe, bien, conf: float) -> bool:
    return (
        do_vat.lop in DO_VAT
        and do_vat.conf >= conf
        and chua_tam(do_vat.hop, bien)
        and dien_tich(bien) <= TI_LE_DO_VAT * dien_tich(do_vat.hop)
    )


def xe_mang_bien(bien, vat_the: list[VatThe]) -> tuple[VatThe | None, str]:
    """Trả về (xe mang biển, "") hoặc (None, lý do loại)."""
    xe = [
        v
        for v in vat_the
        if v.lop in XE
        and v.conf >= CONF_XE
        and chua_tam(v.hop, bien, NOI_XE)
        and dien_tich(bien) <= TI_LE_XE * dien_tich(v.hop)
    ]
    if not xe:
        return None, "khong nam tren xe"
    # Nhiều xe chồng nhau thì lấy khung nhỏ nhất ôm được biển, thường là xe phía trước.
    gan = min(xe, key=lambda v: dien_tich(v.hop))
    for v in vat_the:
        if nam_tren(v, bien, CONF_DO_VAT) and dien_tich(v.hop) < dien_tich(gan.hop):
            return None, f"nam tren {DO_VAT[v.lop]}"
    return gan, ""


def cat(anh: np.ndarray, hop) -> np.ndarray:
    x1, y1, x2, y2 = hop
    dx, dy = (x2 - x1) * LE, (y2 - y1) * LE
    return anh[max(0, int(y1 - dy)) : int(y2 + dy) + 1, max(0, int(x1 - dx)) : int(x2 + dx) + 1]


class NhanBien:
    def __init__(self, model_bien, model_xe="yolo26m.pt", imgsz: int = 640, device: str | None = None, model_doc=None):
        self.bien = YOLO(model_bien)
        self.xe = YOLO(model_xe)
        self.doc = nap(model_doc, device) if model_doc else None
        self.imgsz, self.device = imgsz, device

    def _chay(self, model: YOLO, anh: np.ndarray, **kw) -> np.ndarray:
        kq = model.predict(anh, device=self.device, verbose=False, **kw)[0]
        return kq.boxes.data.cpu().numpy()

    def tim_vat_the(self, anh: np.ndarray) -> list[VatThe]:
        hop = self._chay(self.xe, anh, imgsz=640, conf=min(CONF_XE, CONF_DO_VAT), classes=[*XE, *DO_VAT])
        return [VatThe(int(h[5]), float(h[4]), tuple(map(float, h[:4]))) for h in hop]

    def tim_bien(self, anh: np.ndarray) -> list[tuple[tuple[float, ...], float]]:
        hop = self._chay(self.bien, anh, imgsz=self.imgsz, conf=CONF_BIEN)
        return [(tuple(map(float, h[:4])), float(h[4])) for h in hop]

    def xet(self, anh: np.ndarray, bien, vat_the: list[VatThe]) -> tuple[VatThe | None, str]:
        """Như xe_mang_bien, thêm một lượt soi gần quanh biển để tìm bàn ghế."""
        xe, ly_do = xe_mang_bien(bien, vat_the)
        if xe is None:
            return xe, ly_do
        x, y = (bien[0] + bien[2]) / 2, (bien[1] + bien[3]) / 2
        nua = VUNG_SOI * max(bien[2] - bien[0], bien[3] - bien[1]) / 2
        x0, y0 = max(0, int(x - nua)), max(0, int(y - nua))
        vung = anh[y0 : int(y + nua) + 1, x0 : int(x + nua) + 1]
        trong_vung = (bien[0] - x0, bien[1] - y0, bien[2] - x0, bien[3] - y0)
        for h in self._chay(self.xe, vung, imgsz=416, conf=CONF_DO_VAT_SOI, classes=[*DO_VAT]):
            if nam_tren(VatThe(int(h[5]), float(h[4]), tuple(map(float, h[:4]))), trong_vung, CONF_DO_VAT_SOI):
                return None, f"nam tren {DO_VAT[int(h[5])]}"
        return xe, ""

    def __call__(self, anh: np.ndarray) -> tuple[list[VatThe], list[dict]]:
        vat_the = self.tim_vat_the(anh)
        if not any(v.lop in XE and v.conf >= CONF_XE for v in vat_the):
            return vat_the, []  # không có xe thì khỏi quét biển
        kq = []
        for hop, conf in self.tim_bien(anh):
            xe, ly_do = self.xet(anh, hop, vat_the)
            kq.append({"hop": hop, "conf": conf, "xe": xe, "ly_do": ly_do, "chu": "", "chac": False})
        self.doc_chu(anh, [b for b in kq if b["xe"]])
        return vat_the, kq

    def doc_chu(self, anh: np.ndarray, bien: list[dict]) -> None:
        if self.doc is None or not bien:
            return
        for b, (chu, conf) in zip(bien, self.doc.doc([cat(anh, b["hop"]) for b in bien])):
            b["chu"], b["chac"] = chu, conf >= CONF_CHU and dung_dang(chu)


def ve(anh: np.ndarray, vat_the: list[VatThe], bien: list[dict]) -> np.ndarray:
    """Xe khung xanh dương, biển được nhận khung xanh lá, biển bị loại khung đỏ."""
    ra = anh.copy()
    day = max(2, round(max(anh.shape[:2]) / 400))
    co = max(0.5, max(anh.shape[:2]) / 1200)

    def khung(hop, mau, chu):
        x1, y1, x2, y2 = map(int, hop)
        cv2.rectangle(ra, (x1, y1), (x2, y2), mau, day)
        cv2.putText(ra, chu, (x1, max(y1 - 5, int(20 * co))), cv2.FONT_HERSHEY_SIMPLEX, co, mau, day)

    for v in vat_the:
        if v.lop in XE and v.conf >= CONF_XE:
            khung(v.hop, (255, 128, 0), XE[v.lop])
    for b in bien:
        # OpenCV không vẽ được chữ Đ.
        chu = b["chu"].replace("Đ", "D") + ("" if b["chac"] else "?") if b["chu"] else "bien so"
        khung(b["hop"], (0, 200, 0) if b["xe"] else (0, 0, 255), chu if b["xe"] else b["ly_do"])
    return ra


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("anh", type=Path, help="tệp ảnh hoặc thư mục ảnh")
    ap.add_argument("--model", type=Path, required=True, help="mô hình tìm biển đã train")
    ap.add_argument("--model-doc", type=Path, help="mô hình đọc chữ đã train, bỏ trống thì không đọc")
    ap.add_argument("--model-xe", default="yolo26m.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--ra", type=Path, default=Path("ket_qua/nhan_bien"))
    args = ap.parse_args()

    tep = sorted(p for p in args.anh.iterdir() if p.suffix.lower() in DUOI_ANH) if args.anh.is_dir() else [args.anh]
    may = NhanBien(args.model, args.model_xe, args.imgsz, args.device, args.model_doc)
    args.ra.mkdir(parents=True, exist_ok=True)
    dong = []
    for p in tep:
        anh = cv2.imread(str(p))
        if anh is None:
            print(f"{p.name}: không mở được ảnh")
            continue
        vat_the, bien = may(anh)
        cv2.imwrite(str(args.ra / f"{p.stem}.jpg"), ve(anh, vat_the, bien))
        so_xe = sum(v.lop in XE and v.conf >= CONF_XE for v in vat_the)
        nhan = [b for b in bien if b["xe"]]
        print(f"{p.name}: {so_xe} xe, nhận {len(nhan)} biển, loại {len(bien) - len(nhan)}", *(b["chu"] + ("" if b["chac"] else "?") for b in nhan if b["chu"]))
        for b in bien:
            x1, y1, x2, y2 = (round(v, 1) for v in b["hop"])
            loai = XE[b["xe"].lop] if b["xe"] else ""
            dong.append([p.name, bool(b["xe"]), b["chu"], b["chac"], loai, b["ly_do"], round(b["conf"], 3), x1, y1, x2, y2])
    cot = ["anh", "nhan", "chu", "chac", "loai_xe", "ly_do_loai", "conf", "x1", "y1", "x2", "y2"]
    pd.DataFrame(dong, columns=cot).to_csv(args.ra / "bien.csv", index=False)
    print(f"Đã ghi {args.ra}")


if __name__ == "__main__":
    main()
