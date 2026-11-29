from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

SHADOW_LEVEL = 0.8


def gt_paper_background(g: np.ndarray) -> np.ndarray:
    closed = cv2.morphologyEx(g, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    return cv2.medianBlur(closed, 21).astype(np.float64)


@dataclass
class IlluminationMaps:
    a_hat: np.ndarray
    a_norm: np.ndarray
    b_true: np.ndarray
    paper: np.ndarray
    lit_level: float


def illumination_maps(s: np.ndarray, g: np.ndarray, shadow_mask: np.ndarray, sigma: float = 2.0) -> IlluminationMaps:
    if s.ndim != 2 or s.shape != g.shape or s.shape != shadow_mask.shape or not s.size:
        raise ValueError("Ảnh bóng, ảnh tham chiếu và mặt nạ phải cùng kích thước 2D.")
    bg = gt_paper_background(g)
    paper = g.astype(np.float64) >= 0.85 * bg
    ratio = s.astype(np.float64) / np.maximum(g.astype(np.float64), 1.0)
    m = paper.astype(np.float64)
    num = gaussian_filter(ratio * m, sigma)
    den = gaussian_filter(m, sigma)
    a_hat = np.where(den > 0.05, num / np.maximum(den, 1e-6), np.nan)
    if np.isnan(a_hat).any():
        num2, den2 = gaussian_filter(ratio * m, 4 * sigma), gaussian_filter(m, 4 * sigma)
        a_hat = np.where(np.isnan(a_hat), num2 / np.maximum(den2, 1e-6), a_hat)
    lit = paper & (shadow_mask == 0)
    if not paper.any():
        raise ValueError("Ảnh tham chiếu thiếu điểm giấy để chuẩn hóa chiếu sáng.")
    lit_level = float(np.median(a_hat[lit])) if lit.sum() > 100 else float(np.percentile(a_hat[paper], 95))
    if not np.isfinite(lit_level) or lit_level <= 0:
        raise ValueError("Mức sáng tham chiếu bằng 0 hoặc không xác định.")
    return IlluminationMaps(a_hat, a_hat / lit_level, a_hat * bg, paper, lit_level)


def boundary_geometry(a_norm: np.ndarray, box: tuple[int, int, int, int], margin: int = 12) -> tuple[float, float, float]:
    x, y, w, h = box
    y0, y1 = max(0, y - margin), min(a_norm.shape[0], y + h + margin)
    x0, x1 = max(0, x - margin), min(a_norm.shape[1], x + w + margin)
    patch = gaussian_filter(a_norm[y0:y1, x0:x1], 1.0)
    gx = cv2.Sobel(patch, cv2.CV_64F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(patch, cv2.CV_64F, 0, 1, ksize=3) / 8.0
    mag = np.hypot(gx, gy)
    gmax = float(np.percentile(mag, 99.5))
    delta = float(np.percentile(patch, 95) - np.percentile(patch, 5))
    if gmax < 1e-6:
        return float("nan"), float("nan"), 0.0
    sel = mag >= 0.5 * gmax
    phi = np.arctan2(gy[sel], gx[sel])
    z = np.sum(mag[sel] * np.exp(4j * phi))
    phi0 = np.degrees(np.angle(z) / 4.0)
    coherence = float(np.abs(z) / max(np.sum(mag[sel]), 1e-9))
    return delta / gmax, float(abs(phi0)), coherence


def line_shadow_stats(maps: IlluminationMaps, box: tuple[int, int, int, int]) -> dict[str, float]:
    x, y, w, h = box
    a = maps.a_norm[y : y + h, x : x + w][maps.paper[y : y + h, x : x + w]]
    if a.size < 20:
        return {"C": float("nan"), "shadow_frac": float("nan"), "a_lo": float("nan"), "a_hi": float("nan")}
    lo, hi = float(np.percentile(a, 5)), float(np.percentile(a, 95))
    return {"C": 1.0 - lo / hi if hi > 0 else float("nan"), "shadow_frac": float(np.mean(a < SHADOW_LEVEL)), "a_lo": lo, "a_hi": hi}


def dark_side_bias(
    b_hat: np.ndarray,
    maps: IlluminationMaps,
    box: tuple[int, int, int, int],
    lit_offset: float,
    band_px: int = 20,
) -> float:
    x, y, w, h = box
    m = band_px + 5
    y0, y1 = max(0, y - m), min(maps.a_norm.shape[0], y + h + m)
    x0, x1 = max(0, x - m), min(maps.a_norm.shape[1], x + w + m)
    a = maps.a_norm[y0:y1, x0:x1]
    paper_line = maps.paper[y:y + h, x:x + w]
    a_line = maps.a_norm[y:y + h, x:x + w][paper_line]
    if a_line.size < 20:
        return float("nan")
    mid = (np.percentile(a_line, 5) + np.percentile(a_line, 95)) / 2.0
    dark = (a < mid).astype(np.uint8)
    dist = cv2.distanceTransform(dark, cv2.DIST_L2, 5)
    sel = np.zeros_like(dark, dtype=bool)
    sel[y - y0 : y - y0 + h, x - x0 : x - x0 + w] = True
    sel &= (dark == 1) & (dist <= band_px) & maps.paper[y0:y1, x0:x1]
    if sel.sum() < 10:
        return float("nan")
    bt = maps.b_true[y0:y1, x0:x1][sel]
    rel = (b_hat[y0:y1, x0:x1][sel] - bt) / np.maximum(bt, 1.0)
    return float(np.median(rel) - lit_offset)


def lit_offset(b_hat: np.ndarray, maps: IlluminationMaps, shadow_mask: np.ndarray) -> float:
    far_lit = maps.paper & (cv2.dilate(shadow_mask, np.ones((61, 61), np.uint8)) == 0)
    if far_lit.sum() < 100:
        far_lit = maps.paper & (maps.a_norm > 0.95)
    if not far_lit.any():
        return float("nan")
    rel = (b_hat[far_lit] - maps.b_true[far_lit]) / np.maximum(maps.b_true[far_lit], 1.0)
    return float(np.median(rel))


def noise_sigma(img: np.ndarray, region: np.ndarray) -> float:
    lap = img.astype(np.float64) - gaussian_filter(img.astype(np.float64), 1.0)
    v = lap[region]
    # For white noise, std((I - G) * noise) = std(noise) * ||delta - G||_2.
    impulse = np.zeros((9, 9))
    impulse[4, 4] = 1.0
    gain = np.linalg.norm(impulse - gaussian_filter(impulse, 1.0, mode="constant"))
    return float(1.4826 * np.median(np.abs(v - np.median(v))) / gain) if v.size > 50 else float("nan")
