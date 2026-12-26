"""Nhận diện biển số trên video: theo từng biển qua các khung hình rồi bỏ phiếu chữ đọc được.

Chạy:
    python nhan_bien_video.py xe.mp4 --model ket_qua/tim_bien/weights/best.pt --model-doc ket_qua/doc_bien/doc_bien.pt
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import pandas as pd

from doc_bien import dung_dang, khoang_cach
from nhan_bien import CONF_CHU, NhanBien, ve

SO_LAN_MIN = 2  # biển chỉ hiện ở một khung thì dễ là báo nhầm
KHAC_CHU = 3  # hai lần đọc đều chắc mà khác từ 3 ký tự thì là hai xe khác nhau
GIAY_MAT = 1.0  # quá lâu không thấy lại thì coi là biển khác


@dataclass
class VetBien:
    hop: tuple[float, float, float, float]
    tu: float
    den: float
    so_lan: int = 0
    phieu: Counter = field(default_factory=Counter)
    conf_max: dict[str, float] = field(default_factory=dict)

    def them(self, bien: dict, giay: float) -> None:
        self.hop, self.den = bien["hop"], giay
        self.so_lan += 1
        if bien["chu"]:
            self.phieu[bien["chu"]] += bien["conf_chu"] ** 2
            self.conf_max[bien["chu"]] = max(self.conf_max.get(bien["chu"], 0.0), bien["conf_chu"])

    @property
    def chu(self) -> str:
        return self.phieu.most_common(1)[0][0] if self.phieu else ""

    @property
    def chac(self) -> bool:
        chu = self.chu
        return bool(chu) and self.phieu[chu] > 0.5 * self.phieu.total() and self.conf_max[chu] >= CONF_CHU and dung_dang(chu)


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

    def cap_nhat(self, bien: list[dict], giay: float) -> list[VetBien]:
        """Ghép từng biển vào vết gần nhất, trả về vết tương ứng của mỗi biển."""
        con = [v for v in self.vet if giay - v.den <= GIAY_MAT]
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
        """Mỗi biển một dòng. Vết bị đứt nhưng đọc ra cùng một biển số thì gộp lại."""
        gop: dict[str, dict] = {}
        for n, v in enumerate(v for v in self.vet if v.so_lan >= SO_LAN_MIN):
            d = gop.setdefault(v.chu or f"?{n}", {"chu": v.chu, "chac": False, "so_lan": 0, "tu_giay": v.tu, "den_giay": v.den})
            d["chac"] |= v.chac
            d["so_lan"] += v.so_lan
            d["tu_giay"], d["den_giay"] = min(d["tu_giay"], v.tu), max(d["den_giay"], v.den)
        return pd.DataFrame(gop.values(), columns=["chu", "chac", "so_lan", "tu_giay", "den_giay"]).round(2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("--model", type=Path, required=True, help="mô hình tìm biển đã train")
    ap.add_argument("--model-doc", type=Path, required=True, help="mô hình đọc chữ đã train")
    ap.add_argument("--model-nen", type=Path)
    ap.add_argument("--model-xe", default="yolo26m.pt")
    ap.add_argument("--buoc", type=int, default=3, help="xử lý một khung trong mỗi BUOC khung")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--ra", type=Path, default=Path("ket_qua/video"))
    args = ap.parse_args()

    vao = cv2.VideoCapture(str(args.video))
    if not vao.isOpened():
        raise SystemExit(f"Không mở được {args.video}")
    fps = vao.get(cv2.CAP_PROP_FPS) or 25.0
    may = NhanBien(args.model, args.model_xe, args.imgsz, args.device, args.model_doc, args.model_nen)
    theo_doi = TheoDoi()
    args.ra.mkdir(parents=True, exist_ok=True)
    tep_ra = args.ra / f"{args.video.stem}_kq.mp4"
    ra = None
    i = 0
    while True:
        co, anh = vao.read()
        if not co:
            break
        if i % args.buoc == 0:
            vat_the, bien = may(anh)
            nhan = [b for b in bien if b["xe"]]
            for b, vet in zip(nhan, theo_doi.cap_nhat(nhan, i / fps)):
                b["chu"], b["chac"] = vet.chu, vet.chac
            hinh = ve(anh, vat_the, bien)
            if ra is None:
                ra = cv2.VideoWriter(str(tep_ra), cv2.VideoWriter_fourcc(*"mp4v"), fps / args.buoc, hinh.shape[1::-1])
            ra.write(hinh)
        i += 1
    vao.release()
    if ra is None:
        raise SystemExit(f"{args.video} không có khung hình nào")
    ra.release()
    bang = theo_doi.ket_qua()
    bang.to_csv(args.ra / f"{args.video.stem}_bien.csv", index=False)
    print(bang.to_string(index=False) if len(bang) else "Không có biển số nào gắn trên xe.")
    print(f"Đã ghi {tep_ra}")


if __name__ == "__main__":
    main()
