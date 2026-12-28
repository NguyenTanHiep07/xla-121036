"""Mô hình đọc ký tự trên ảnh biển số đã cắt, dùng chung cho biển một dòng và hai dòng."""

from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

KY_TU = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZĐ"
TRONG = len(KY_TU)  # ô không có ký tự
SO_O = 10  # biển dài nhất như 60MĐ2 50102 có 10 ký tự
CAO, RONG = 96, 160
CONF_CHU = 0.7  # điểm thấp nhất để báo chắc khi chuỗi đúng dạng
CONF_MO = 0.4  # chọn sao cho ảnh rõ vẫn đọc như cũ
LE = 0.06  # lúc train biển luôn có chút viền quanh, nên khi đọc cũng phải chừa

# Dân sự (30F 11292, 59N1 47102), quân đội (KP 4787), nước ngoài (80 123NG).
DANG_BIEN = re.compile(r"[1-9]\d[A-ZĐ]{1,2}\d?\d{4,5}|[A-Z]{2}\d{4}|[1-9]\d{4}[A-Z]{1,2}\d?")
# Hai số đầu là mã tỉnh, các mã này chưa cấp cho tỉnh nào.
MA_KHONG_CO = {"10", "13", "42", "44", "45", "46", "87", "91", "96"}


def chuan_hoa(chu: str) -> str:
    return "".join(c for c in chu.upper() if c in KY_TU)


def cho_excel(chu: str) -> str:
    """Tách phần đầu với năm số cuối, vì Excel hiểu 30E00123 là số 30 nhân 10 mũ 123."""
    return re.sub(r"^(\d\dE)(\d+)$", r"\1 \2", chu)


def ma_hoa(chu: str) -> list[int]:
    ma = [KY_TU.index(c) for c in chuan_hoa(chu)]
    if not 0 < len(ma) <= SO_O:
        raise ValueError(f"Nhãn {chu!r} có {len(ma)} ký tự, cần 1 đến {SO_O}.")
    return ma + [TRONG] * (SO_O - len(ma))


def giai_ma(ma) -> str:
    return "".join(KY_TU[i] for i in ma if i != TRONG)


def chon_chu(bang: np.ndarray) -> tuple[str, float]:
    return giai_ma(bang.argmax(1)), float(bang.max(1).min())


def dung_dang(chu: str) -> bool:
    return DANG_BIEN.fullmatch(chu) is not None and chu[:2] not in MA_KHONG_CO


def khoang_cach(a: str, b: str) -> int:
    """Levenshtein, như metrics.py của đồ án OCR."""
    truoc = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        nay = [i]
        for j, y in enumerate(b, 1):
            nay.append(min(truoc[j] + 1, nay[j - 1] + 1, truoc[j - 1] + (x != y)))
        truoc = nay
    return truoc[-1]


def them_le(anh: np.ndarray) -> np.ndarray:
    """Dùng cho ảnh đã cắt sát mép biển, không còn ảnh gốc để lấy dư."""
    dy, dx = round(anh.shape[0] * LE), round(anh.shape[1] * LE)
    return cv2.copyMakeBorder(anh, dy, dy, dx, dx, cv2.BORDER_REPLICATE)


def ve_co_chuan(anh: np.ndarray) -> np.ndarray:
    """Đưa về ảnh xám 96x160, không giữ tỉ lệ. Cao 96 để biển hai dòng chụp xiên vẫn đủ nét."""
    if anh.ndim == 3:
        anh = cv2.cvtColor(anh, cv2.COLOR_BGR2GRAY)
    cach = cv2.INTER_AREA if anh.shape[1] > RONG else cv2.INTER_LINEAR
    return cv2.resize(anh, (RONG, CAO), interpolation=cach)


def cac_ban(anh: np.ndarray) -> list[np.ndarray]:
    """Năm bản của một ảnh biển: để nguyên, cắt vào, nới ra, xoay hai phía. Lấy trung bình thì đỡ sai hơn đọc một lần."""
    cao, rong = anh.shape[:2]
    dy, dx = round(cao * 0.027), round(rong * 0.027)
    noi = cv2.copyMakeBorder(anh, *[round(cao * 0.05)] * 2, *[round(rong * 0.05)] * 2, cv2.BORDER_REPLICATE)
    h, w = noi.shape[:2]
    xoay = [
        cv2.warpAffine(noi, cv2.getRotationMatrix2D((w / 2, h / 2), goc, 1.0), (w, h), borderMode=cv2.BORDER_REPLICATE)
        for goc in (6, -6)
    ]
    return [ve_co_chuan(a) for a in (anh, anh[dy : cao - dy, dx : rong - dx], noi, *xoay)]


def thanh_tensor(ds: list[np.ndarray]) -> torch.Tensor:
    """Chuẩn hóa từng ảnh để bớt phụ thuộc sáng tối và màu nền biển."""
    x = torch.from_numpy(np.stack(ds)).float().unsqueeze(1)
    tb = x.mean(dim=(2, 3), keepdim=True)
    do_lech = x.std(dim=(2, 3), keepdim=True)
    return (x - tb) / (do_lech + 5)


class KhoiThem(nn.Module):
    """Hai lớp tích chập cộng thêm vào đầu vào. Lúc mới tạo thì phần cộng thêm bằng 0."""

    def __init__(self, kenh: int):
        super().__init__()
        self.lop = nn.Sequential(
            nn.Conv2d(kenh, kenh, 3, 1, 1, bias=False), nn.BatchNorm2d(kenh), nn.ReLU(inplace=True),
            nn.Conv2d(kenh, kenh, 3, 1, 1, bias=False), nn.BatchNorm2d(kenh),
        )
        nn.init.zeros_(self.lop[-1].weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x + self.lop(x))


class DocBien(nn.Module):
    """CNN lấy đặc trưng, rồi mỗi ô ký tự tự tìm chỗ cần nhìn trên biển (attention).

    Không cần tách dòng: vị trí trên lưới đặc trưng cho biết ký tự ở dòng nào.
    """

    def __init__(self, kenh: int = 128, lon: bool = False):
        super().__init__()

        def khoi(vao: int, ra: int, buoc) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(vao, ra, 3, buoc, 1, bias=False), nn.BatchNorm2d(ra), nn.ReLU(inplace=True),
                nn.Conv2d(ra, ra, 3, 1, 1, bias=False), nn.BatchNorm2d(ra), nn.ReLU(inplace=True),
            )

        self.cnn = nn.Sequential(khoi(1, 24, 2), khoi(24, 48, 2), khoi(48, 96, 2), khoi(96, kenh, 1))
        self.them = nn.Sequential(*[KhoiThem(kenh) for _ in range(2 if lon else 0)])
        self.vi_tri = nn.Parameter(torch.randn(1, CAO // 8 * RONG // 8, kenh) * 0.02)
        self.tron = nn.TransformerEncoderLayer(kenh, 4, kenh * 2, 0.1, batch_first=True, norm_first=True)
        self.tron_them = nn.Identity()
        if lon:
            self.tron_them = nn.TransformerEncoderLayer(kenh, 4, kenh * 2, 0.1, batch_first=True, norm_first=True)
            for lop in (self.tron_them.self_attn.out_proj, self.tron_them.linear2):
                nn.init.zeros_(lop.weight)
                nn.init.zeros_(lop.bias)
        self.o_chu = nn.Parameter(torch.randn(1, SO_O, kenh) * 0.02)
        self.nhin = nn.TransformerDecoderLayer(kenh, 4, kenh * 2, 0.1, batch_first=True, norm_first=True)
        self.ra = nn.Sequential(nn.LayerNorm(kenh), nn.Linear(kenh, len(KY_TU) + 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = self.them(self.cnn(x)).flatten(2).transpose(1, 2) + self.vi_tri
        dt = self.tron_them(self.tron(dt))
        return self.ra(self.nhin(self.o_chu.expand(x.shape[0], -1, -1), dt))

    @torch.no_grad()
    def xac_suat(self, ds: list[np.ndarray]) -> list[np.ndarray]:
        """Mỗi ảnh biển có viền (BGR hoặc xám) ra một bảng: từng ô ký tự (hàng) giống từng chữ (cột) bao nhiêu."""
        self.eval()
        kq = []
        for i in range(0, len(ds), 32):
            x = thanh_tensor([b for a in ds[i : i + 32] for b in cac_ban(a)]).to(self.vi_tri.device)
            kq += list(self(x).softmax(-1).unflatten(0, (-1, 5)).mean(1).cpu().numpy())
        return kq

    def doc(self, ds: list[np.ndarray]) -> list[tuple[str, float]]:
        """Trả về chuỗi và độ tin cậy của ký tự kém chắc nhất."""
        return [chon_chu(p) for p in self.xac_suat(ds)]


class DocHaiBuoc:
    """Đọc bằng mô hình thường, biển nào quá mờ thì đọc lại bằng mô hình train thêm ảnh nhòe, lóa.

    Mô hình cho ảnh xấu đọc ảnh rõ kém hơn một chút (hay nhầm M với N, D với U) nên không thay hẳn được.
    """

    def __init__(self, thuong: DocBien, anh_xau: DocBien):
        self.thuong, self.anh_xau = thuong, anh_xau

    def xac_suat(self, ds: list[np.ndarray]) -> list[np.ndarray]:
        kq = self.thuong.xac_suat(ds)
        mo = [i for i, bang in enumerate(kq) if chon_chu(bang)[1] < CONF_MO]
        for i, bang in zip(mo, self.anh_xau.xac_suat([ds[i] for i in mo])):
            kq[i] = bang
        return kq


def chon_may(device: str | None) -> str:
    if device is None:
        return "cuda" if torch.cuda.is_available() else "cpu"
    # ultralytics viết GPU là "0", torch cần "cuda:0".
    return f"cuda:{device}" if device.isdigit() else device


def ten_mo(tep: Path | str) -> Path:
    """doc_bien.pt thì mô hình cho ảnh nhòe, lóa là doc_bien_mo.pt nằm cùng chỗ."""
    return Path(tep).with_name(Path(tep).stem + "_mo.pt")


def nap_hai_buoc(tep: Path | str, device: str | None = None) -> DocBien | DocHaiBuoc:
    """Có mô hình cho ảnh nhòe, lóa thì dùng cả hai, không thì chỉ dùng mô hình thường."""
    mo = ten_mo(tep)
    return DocHaiBuoc(nap(tep, device), nap(mo, device)) if mo.is_file() else nap(tep, device)


def nap(tep: Path | str, device: str | None = None, lon: bool = False) -> DocBien:
    """lon=True thì nới mô hình nhỏ thành mô hình lớn. Phần thêm vào chưa làm gì nên vẫn đọc y như cũ, để train tiếp."""
    trong_so = torch.load(tep, map_location="cpu", weights_only=True)
    model = DocBien(lon=lon or any(k.startswith("them.") for k in trong_so))
    thieu, thua = model.load_state_dict(trong_so, strict=False)
    la = [k for k in thieu if not (lon and k.startswith(("them.", "tron_them.")))] + thua
    if la:
        raise ValueError(f"{tep} không phải mô hình đọc biển số này: {la[:3]}")
    return model.to(chon_may(device)).eval()
