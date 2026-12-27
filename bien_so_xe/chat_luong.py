"""Chấm chất lượng ảnh để cân phiếu OCR. Không suy ra ký tự từ điểm này."""

import json
from pathlib import Path

import cv2
import numpy as np


def xam(anh):
    return cv2.cvtColor(anh, cv2.COLOR_BGR2GRAY) if anh.ndim == 3 else anh


def dac_trung(anh):
    a = cv2.resize(xam(anh), (160, 96), interpolation=cv2.INTER_LINEAR)
    net = np.abs(cv2.Laplacian(a, cv2.CV_32F))
    o = a.reshape(4, 24, 5, 32)
    tuong_phan = o.std(axis=(1, 3))
    trang = (o >= 250).mean(axis=(1, 3))
    return np.array(
        [
            a.mean(),
            a.std(),
            (a < 30).mean(),
            trang.mean(),
            trang.max(),
            net.mean(),
            net.std(),
            (net > 50).mean(),
            tuong_phan.mean(),
            tuong_phan.min(),
            tuong_phan.max(),
            (tuong_phan < 8).mean(),
        ]
    )


def nap_diem(tep):
    p = json.loads(Path(tep).read_text())
    w = np.array(p["w"])
    if w.shape != (12,) or not np.isfinite(w).all() or not np.isfinite(p["b"]):
        raise ValueError("Sai trọng số chất lượng")
    return lambda a: float(1 / (1 + np.exp(-np.clip(dac_trung(a) @ w + p["b"], -40, 40))))


def nan(anh):
    """Chỉ nắn khi tìm thấy tứ giác lớn, lồi và không suy biến."""
    a = xam(anh)
    h, w = a.shape
    if min(h, w) < 20:
        return a
    canh = cv2.Canny(cv2.GaussianBlur(a, (3, 3), 0), 40, 120)
    ds, _ = cv2.findContours(canh, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(ds, key=cv2.contourArea, reverse=True)[:6]:
        g = cv2.approxPolyDP(c, 0.025 * cv2.arcLength(c, True), True)
        if len(g) != 4 or not cv2.isContourConvex(g) or cv2.contourArea(g) < 0.52 * w * h:
            continue
        g = g.reshape(4, 2).astype(np.float32)
        t, d = g.sum(1), g[:, 0] - g[:, 1]
        p = g[[t.argmin(), d.argmax(), t.argmax(), d.argmin()]]
        if np.min(np.linalg.norm(p - np.roll(p, 1, axis=0), axis=1)) < 0.35 * h or len(np.unique(p, axis=0)) < 4:
            continue
        dich = np.float32([[0.05, 0.05], [0.95, 0.05], [0.95, 0.95], [0.05, 0.95]]) * np.float32([w, h])
        return cv2.warpPerspective(a, cv2.getPerspectiveTransform(p, dich), (w, h), borderMode=cv2.BORDER_REPLICATE)
    return a


def cuu_anh(anh):
    a = nan(anh)
    if a.mean() < 85:
        a = np.uint8(255 * (a / 255.0) ** 0.65)
    return cv2.createCLAHE(clipLimit=2, tileGridSize=(4, 3)).apply(a)
