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

from chat_luong import cuu_anh, nap_diem
from doc_bien import CONF_CHU, LE, cho_excel, chon_chu, dung_dang, nap_hai_buoc
from du_lieu import DUOI_ANH, doc_anh, ghi_anh

# Mã lớp COCO của mô hình tìm xe có sẵn.
XE = {2: "o to", 3: "xe may", 5: "xe buyt", 7: "xe tai"}
# Xe đạp và xe đạp điện không có biển số. Nhưng xe máy điện loại nhỏ hay bị nhận thành xe đạp mà lại có biển,
# nên biển trên "xe đạp" vẫn được nhận nếu nền quanh biển rất giống xe.
XE_DAP = {1: "xe dap"}
DO_VAT = {13: "bang ghe", 56: "ghe", 57: "ghe sofa", 59: "giuong", 60: "ban"}

# Các ngưỡng chọn trên tập val.
CONF_XE = 0.15
CONF_XE_YEU = 0.05  # khung xe yếu cỡ này chỉ được tính khi nền quanh biển trông rất giống xe
CONF_NEN_CHAC = 0.9
# Camera cổng bãi xe chụp gần, xe tràn khung hình nên cỡ 640 hay bỏ sót. Nhìn lại ở cỡ nhỏ thì ra.
CO_XE_GAN = (320, 192)
CO_XE_VOT = (256, 128)  # chỉ dùng khi các cỡ trên không thấy xe nào
CONF_DO_VAT = 0.15
CONF_BIEN = 0.25
NOI_XE = 0.05  # nới khung xe mỗi phía 5% vì biển hay nằm sát mép
TI_LE_XE = 0.5  # biển chiếm quá nửa khung xe thì khung đó không phải là xe
TI_LE_DO_VAT = 0.8
# Soi lại vùng rộng gấp 3 lần biển: bàn ghế nhỏ đứng trước xe thường chỉ lộ ra khi phóng to.
VUNG_SOI = 3
CONF_DO_VAT_SOI = 0.2

VUNG_NEN = 4  # ô nền quanh biển, rộng gấp mấy lần cạnh dài của biển
CO_NEN = 128
LE_GAN = 20
CONF_NEN = 0.5  # xác suất nền là xe thấp hơn mức này thì loại



@dataclass
class VatThe:
    lop: int
    conf: float
    hop: tuple[float, float, float, float]  # x1, y1, x2, y2


def dien_tich(h) -> float:
    return max(0.0, h[2] - h[0]) * max(0.0, h[3] - h[1])


def bo_trung(ds: list, nguong: float) -> list:
    """Bỏ hộp gần trùng hộp chắc hơn. Phần tử là (hop, conf, ...)."""
    giu = []
    for d in sorted(ds, key=lambda d: -d[1]):
        for g in giu:
            a, b = d[0], g[0]
            giao = dien_tich((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))
            if giao > nguong * (dien_tich(a) + dien_tich(b) - giao):
                break
        else:
            giu.append(d)
    return giu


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


def xe_mang_bien(bien, vat_the: list[VatThe], conf_xe: float = CONF_XE, loai=XE) -> tuple[VatThe | None, str]:
    """Trả về (xe mang biển, "") hoặc (None, lý do loại)."""
    xe = [
        v
        for v in vat_the
        if v.lop in loai
        and v.conf >= conf_xe
        and chua_tam(v.hop, bien, NOI_XE)
        and dien_tich(bien) <= TI_LE_XE * dien_tich(v.hop)
    ]
    if not xe:
        return None, "khong nam tren xe"
    xe = [v for v in xe if v.lop in XE] or xe
    # Hộp nhỏ cắt sát mép ảnh đôi khi nhầm xe máy thành ô tô.
    # Khi hai lớp mâu thuẫn, không cho hộp yếu hơn nhiều đổi loại xe.
    tot = max(xe, key=lambda v: v.conf)
    xe = [v for v in xe if v.lop == tot.lop or v.conf >= min(0.5, tot.conf - 0.2)]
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


def cat_nen(anh: np.ndarray, hop) -> np.ndarray:
    """Ô vuông quanh biển, tô xám chính cái biển để mô hình chỉ nhìn nền."""
    x1, y1, x2, y2 = hop
    canh = max(VUNG_NEN * max(x2 - x1, y2 - y1), 2)
    k = CO_NEN / canh
    goc_x, goc_y = (x1 + x2 - canh) / 2, (y1 + y2 - canh) / 2
    if k < 0.5:  # thu nhỏ nhiều thì phải làm mờ trước, không thì bị răng cưa
        thu = 2 * k
        anh = cv2.resize(anh, None, fx=thu, fy=thu, interpolation=cv2.INTER_AREA)
        k, goc_x, goc_y = 0.5, goc_x * thu, goc_y * thu
    m = np.float32([[k, 0, -goc_x * k], [0, k, -goc_y * k]])
    o = cv2.warpAffine(anh, m, (CO_NEN, CO_NEN), flags=cv2.INTER_AREA, borderValue=(114, 114, 114))
    w, h = (x2 - x1) / canh * CO_NEN * 0.55, (y2 - y1) / canh * CO_NEN * 0.55
    c = CO_NEN / 2
    cv2.rectangle(o, (round(c - w), round(c - h)), (round(c + w), round(c + h)), (114, 114, 114), -1)
    return o


class NhanBien:
    diem_anh = None
    thu_lai = False
    nhanh = False

    def __init__(self, model_bien, model_xe="yolo26m.pt", imgsz: int = 640, device: str | None = None, model_doc=None, model_nen=None):
        thieu = [str(m) for m in (model_bien, model_doc, model_nen) if m and not Path(m).exists()]
        if thieu:
            raise SystemExit(f"Không có tệp mô hình {', '.join(thieu)}.")
        self.bien = YOLO(model_bien)
        self.xe = YOLO(model_xe)
        if model_doc and Path(model_doc).suffix == ".onnx":
            from doc_onnx import DocOnnx
            self.doc = DocOnnx(model_doc)
        else:
            self.doc = nap_hai_buoc(model_doc, device) if model_doc else None
        self.nen = YOLO(model_nen) if model_nen else None
        self.imgsz, self.device = imgsz, device

    def _chay(self, model: YOLO, anh: np.ndarray, **kw) -> np.ndarray:
        kq = model.predict(anh, device=self.device, verbose=False, **kw)[0]
        return kq.boxes.data.cpu().numpy()

    def tim_vat_the(self, anh: np.ndarray) -> list[VatThe]:
        hop = self._chay(self.xe, anh, imgsz=640, conf=CONF_XE_YEU, classes=[*XE, *XE_DAP, *DO_VAT])
        cac_co = () if self.nhanh and np.any(np.isin(hop[:, 5], list(XE)) & (hop[:, 4] >= CONF_XE)) else (*CO_XE_GAN, *CO_XE_VOT)
        for co in cac_co:
            if co in CO_XE_GAN or not np.isin(hop[:, 5], [*XE]).any():
                hop = np.concatenate([hop, self._chay(self.xe, anh, imgsz=co, conf=CONF_XE_YEU, classes=[*XE, *XE_DAP])])
        ds = [(tuple(map(float, h[:4])), float(h[4]), int(h[5])) for h in hop]
        # Một chiếc bán tải hay bị khoanh hai lần, vừa là ô tô vừa là xe tải.
        ds = [x for nhom in (XE, XE_DAP) for x in bo_trung([d for d in ds if d[2] in nhom], 0.6)] + [d for d in ds if d[2] in DO_VAT]
        return [VatThe(lop, conf, hop) for hop, conf, lop in ds]

    def tim_bien(self, anh: np.ndarray) -> list[tuple[tuple[float, ...], float]]:
        hop = self._chay(self.bien, anh, imgsz=self.imgsz, conf=CONF_BIEN)
        return bo_trung([(tuple(map(float, h[:4])), float(h[4])) for h in hop], 0.5)

    def xet(self, anh: np.ndarray, bien, vat_the: list[VatThe]) -> tuple[VatThe | None, str]:
        """Như xe_mang_bien, thêm một lượt soi gần quanh biển để tìm bàn ghế."""
        xe, ly_do = xe_mang_bien(bien, vat_the)
        yeu = xe is None and self.nen is not None
        if yeu:
            xe, ly_do = xe_mang_bien(bien, vat_the, CONF_XE_YEU, XE | XE_DAP)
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
        if self.nen is not None and self.nen_la_xe(anh, bien) < (CONF_NEN_CHAC if yeu else CONF_NEN):
            return None, "nen khong phai xe"
        return xe, ""

    def nen_la_xe(self, anh: np.ndarray, bien) -> float:
        """Xác suất biển gắn trên xe, trung bình ba cách nhìn: để nguyên, lật ngang, nhìn gần hơn."""
        o = cat_nen(anh, bien)
        gan = cv2.resize(o[LE_GAN:-LE_GAN, LE_GAN:-LE_GAN], (CO_NEN, CO_NEN))
        kq = self.nen.predict([o, o[:, ::-1].copy(), gan], imgsz=CO_NEN, device=self.device, verbose=False)
        lop = next(i for i, ten in kq[0].names.items() if ten == "xe")
        return float(np.mean([float(k.probs.data[lop]) for k in kq]))

    def __call__(self, anh: np.ndarray) -> tuple[list[VatThe], list[dict]]:
        vat_the = self.tim_vat_the(anh)
        if not any(v.lop in XE and v.conf >= CONF_XE or v.lop in XE | XE_DAP and self.nen is not None for v in vat_the):
            return vat_the, []  # không có xe thì khỏi quét biển
        kq = []
        for hop, conf in self.tim_bien(anh):
            xe, ly_do = self.xet(anh, hop, vat_the)
            kq.append({"hop": hop, "conf": conf, "xe": xe, "ly_do": ly_do, "chu": "", "conf_chu": 0.0, "chac": False})
        self.doc_chu(anh, [b for b in kq if b["xe"]])
        return vat_the, kq

    def doc_chu(self, anh: np.ndarray, bien: list[dict]) -> None:
        if self.doc is None or not bien:
            return
        cat_bien = [cat(anh, b["hop"]) for b in bien]
        kho = []
        for b, a, bang in zip(bien, cat_bien, self.doc.xac_suat(cat_bien)):
            if self.diem_anh:
                b["chat_luong"] = 0.25 + 0.75 * self.diem_anh(a)
            chu, conf = chon_chu(bang)
            b["bang"], b["chu"], b["conf_chu"], b["chac"] = bang, chu, conf, conf >= CONF_CHU and dung_dang(chu)
            if self.thu_lai and not b["chac"]:
                kho.append((b, cuu_anh(a)))
        if kho:
            for (b, _), lai in zip(kho, self.doc.xac_suat([a for _, a in kho])):
                bang = (b["bang"] + lai) / 2
                chu, conf = chon_chu(bang)
                if dung_dang(chu) and conf > b["conf_chu"]:
                    # Một ảnh xử lý hai cách vẫn chỉ tính là một phiếu.
                    b.update(bang=bang, chu=chu, conf_chu=conf, chac=conf >= CONF_CHU)


def tuy_chon(ap):
    ap.add_argument("--chat-luong", type=Path, help="trọng số JSON để cân phiếu theo ảnh")
    ap.add_argument("--thu-lai", action="store_true", help="nắn và cân sáng khi OCR chưa chắc")
    ap.add_argument("--nhanh", action="store_true", help="bỏ dò đa tỉ lệ khi đã thấy xe rõ")


def cau_hinh(may, args):
    may.diem_anh = nap_diem(args.chat_luong) if args.chat_luong else None
    may.thu_lai, may.nhanh = args.thu_lai, args.nhanh


def ten_loai(xe: VatThe, bien: dict | None = None) -> str:
    """Tên loại xe để ghi bảng. Xe đã có biển số thì không thể là xe đạp."""
    if bien is None:
        return (XE | XE_DAP)[xe.lop]
    return "xe may dien" if "MĐ" in bien["chu"] else XE.get(xe.lop, "xe may")


def ve(anh: np.ndarray, vat_the: list[VatThe], bien: list[dict]) -> np.ndarray:
    """Xe khung xanh dương, biển được nhận khung xanh lá, biển bị loại khung đỏ."""
    ra = anh.copy()
    day = max(2, round(max(anh.shape[:2]) / 400))
    co = max(0.5, max(anh.shape[:2]) / 1200)

    def khung(hop, mau, chu):
        x1, y1, x2, y2 = map(int, hop)
        cv2.rectangle(ra, (x1, y1), (x2, y2), mau, day)
        cv2.putText(ra, chu, (x1, max(y1 - 5, int(26 * co))), cv2.FONT_HERSHEY_SIMPLEX, co, mau, day)

    for v in vat_the:
        if v.lop in XE | XE_DAP and v.conf >= CONF_XE:
            khung(v.hop, (255, 128, 0), ten_loai(v))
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
    ap.add_argument("--model-nen", type=Path, help="mô hình nhìn nền quanh biển, bỏ trống thì chỉ dựa vào khung xe và bàn ghế")
    ap.add_argument("--model-xe", default="yolo26m.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--ra", type=Path, default=Path("ket_qua/nhan_bien"))
    tuy_chon(ap)
    args = ap.parse_args()

    if not args.anh.exists():
        raise SystemExit(f"Không có {args.anh}")
    if args.ra.resolve() == (args.anh if args.anh.is_dir() else args.anh.parent).resolve():
        raise SystemExit("--ra trùng thư mục ảnh vào, sẽ ghi đè ảnh gốc.")
    tep = sorted(p for p in args.anh.iterdir() if p.suffix.lower() in DUOI_ANH) if args.anh.is_dir() else [args.anh]
    may = NhanBien(args.model, args.model_xe, args.imgsz, args.device, args.model_doc, args.model_nen)
    cau_hinh(may, args)
    args.ra.mkdir(parents=True, exist_ok=True)
    dong = []
    for p in tep:
        anh = doc_anh(p)
        if anh is None:
            print(f"{p.name}: không mở được ảnh")
            continue
        vat_the, bien = may(anh)
        ghi_anh(args.ra / p.name, ve(anh, vat_the, bien))
        so_xe = sum(v.lop in XE | XE_DAP and v.conf >= CONF_XE for v in vat_the)
        nhan = [b for b in bien if b["xe"]]
        print(f"{p.name}: {so_xe} xe, nhận {len(nhan)} biển, loại {len(bien) - len(nhan)}", *(b["chu"] + ("" if b["chac"] else "?") for b in nhan if b["chu"]))
        for b in bien:
            x1, y1, x2, y2 = (round(v, 1) for v in b["hop"])
            loai = ten_loai(b["xe"], b) if b["xe"] else ""
            dong.append([p.name, bool(b["xe"]), b["chu"], b["chac"], loai, b["ly_do"], round(b["conf"], 3), x1, y1, x2, y2])
    cot = ["anh", "nhan", "chu", "chac", "loai_xe", "ly_do_loai", "conf", "x1", "y1", "x2", "y2"]
    bang = pd.DataFrame(dong, columns=cot)
    bang.assign(chu=bang["chu"].map(cho_excel)).to_csv(args.ra / "bien.csv", index=False, encoding="utf-8-sig")  # để Excel hiện đúng chữ Đ
    print(f"Đã ghi {args.ra}")


if __name__ == "__main__":
    main()
