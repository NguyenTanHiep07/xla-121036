from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

SHADOW_LEVEL = 0.8


def gt_paper_background(g: np.ndarray) -> np.ndarray:
    if g.ndim != 2 or not g.size:
        raise ValueError("Ảnh tham chiếu phải là mảng 2D khác rỗng.")
    if g.dtype != np.uint8:
        g = np.clip(np.round(np.nan_to_num(g.astype(np.float64), nan=0.0, posinf=255.0, neginf=0.0)), 0, 255).astype(np.uint8)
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
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Độ lệch chuẩn sigma phải dương và hữu hạn.")
    s_f = s.astype(np.float64)
    g_f = g.astype(np.float64)
    if not np.isfinite(s_f).all() or not np.isfinite(g_f).all():
        raise ValueError("Ảnh đầu vào không được chứa NaN hoặc Inf.")
    if (s_f < 0).any() or (g_f < 0).any():
        raise ValueError("Cường độ ảnh đầu vào không được âm.")
    bg = gt_paper_background(g)
    paper = (bg > 0.0) & (g_f >= 0.85 * bg)
    if not paper.any():
        raise ValueError("Mức sáng tham chiếu không xác định do thiếu điểm giấy.")
    ratio = s_f / np.maximum(g_f, 1.0)
    m = paper.astype(np.float64)
    num = gaussian_filter(ratio * m, sigma)
    den = gaussian_filter(m, sigma)
    a_hat = np.where(den > 0.05, num / np.maximum(den, 1e-6), np.nan)
    if np.isnan(a_hat).any():
        num2, den2 = gaussian_filter(ratio * m, 4 * sigma), gaussian_filter(m, 4 * sigma)
        a_hat = np.where(np.isnan(a_hat) & (den2 > 1e-6), num2 / np.maximum(den2, 1e-6), a_hat)
    if np.isnan(a_hat).any():
        valid = np.isfinite(a_hat)
        if valid.any():
            indices = np.asarray(distance_transform_edt(~valid, return_distances=False, return_indices=True))
            a_hat = a_hat[indices[0], indices[1]]
        else:
            a_hat = np.full_like(ratio, float(np.median(ratio[paper])))
    lit = paper & (shadow_mask == 0)
    lit_level = float(np.median(a_hat[lit])) if lit.sum() > 100 else float(np.percentile(a_hat[paper], 95))
    if not np.isfinite(lit_level) or lit_level <= 0:
        raise ValueError("Mức sáng tham chiếu bằng 0 hoặc không xác định.")
    return IlluminationMaps(a_hat, a_hat / lit_level, a_hat * bg, paper, lit_level)


def boundary_geometry(a_norm: np.ndarray, box: tuple[int, int, int, int], margin: int = 12) -> tuple[float, float, float]:
    if a_norm.ndim != 2 or not a_norm.size:
        raise ValueError("Bản đồ chiếu sáng phải là mảng 2D khác rỗng.")
    if margin < 0:
        raise ValueError("Lề margin không được âm.")
    x, y, w, h = box
    if w <= 0 or h <= 0:
        return float("nan"), float("nan"), 0.0
    H, W = a_norm.shape
    bx0, by0 = max(0, x), max(0, y)
    bx1, by1 = min(W, x + w), min(H, y + h)
    if bx0 >= bx1 or by0 >= by1:
        return float("nan"), float("nan"), 0.0
    y0, y1 = max(0, y - margin), min(H, y + h + margin)
    x0, x1 = max(0, x - margin), min(W, x + w + margin)
    raw = a_norm[y0:y1, x0:x1].astype(np.float64, copy=False)
    if not np.isfinite(raw).all():
        return float("nan"), float("nan"), 0.0
    patch = gaussian_filter(raw, 1.0)
    gx = cv2.Sobel(patch, cv2.CV_64F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(patch, cv2.CV_64F, 0, 1, ksize=3) / 8.0
    mag = np.hypot(gx, gy)
    gmax = float(np.percentile(mag, 99.5))
    delta = float(np.percentile(patch, 95) - np.percentile(patch, 5))
    if not np.isfinite(gmax) or gmax < 1e-6:
        return float("nan"), float("nan"), 0.0
    sel = mag >= 0.5 * gmax
    w_sum = float(np.sum(mag[sel]))
    if not sel.any() or w_sum <= 1e-12:
        return float("nan"), float("nan"), 0.0
    phi = np.arctan2(gy[sel], gx[sel])
    z = np.sum(mag[sel] * np.exp(4j * phi))
    coherence = float(np.abs(z) / max(w_sum, 1e-9))
    if float(np.abs(z)) <= 1e-12 * w_sum:
        return delta / gmax, float("nan"), 0.0
    phi0 = np.degrees(np.angle(z) / 4.0)
    return delta / gmax, float(abs(phi0)), coherence


def line_shadow_stats(maps: IlluminationMaps, box: tuple[int, int, int, int]) -> dict[str, float]:
    nan_stats = {"C": float("nan"), "shadow_frac": float("nan"), "a_lo": float("nan"), "a_hi": float("nan")}
    x, y, w, h = box
    if w <= 0 or h <= 0:
        return nan_stats
    y0, y1 = max(0, y), min(maps.a_norm.shape[0], y + h)
    x0, x1 = max(0, x), min(maps.a_norm.shape[1], x + w)
    if y0 >= y1 or x0 >= x1:
        return nan_stats
    a = maps.a_norm[y0:y1, x0:x1][maps.paper[y0:y1, x0:x1]]
    a = a[np.isfinite(a)]
    if a.size < 20:
        return nan_stats
    lo, hi = float(np.percentile(a, 5)), float(np.percentile(a, 95))
    return {"C": 1.0 - lo / hi if hi > 0 else float("nan"), "shadow_frac": float(np.mean(a < SHADOW_LEVEL)), "a_lo": lo, "a_hi": hi}


def dark_side_bias(
    b_hat: np.ndarray,
    maps: IlluminationMaps,
    box: tuple[int, int, int, int],
    lit_offset: float,
    band_px: int = 20,
) -> float:
    if b_hat.shape != maps.b_true.shape:
        raise ValueError("Bản đồ nền ước lượng và bản đồ chiếu sáng phải cùng kích thước.")
    if band_px < 0:
        raise ValueError("Bề rộng dải band_px không được âm.")
    if not np.isfinite(lit_offset):
        return float("nan")
    x, y, w, h = box
    if w <= 0 or h <= 0:
        return float("nan")
    H, W = maps.a_norm.shape
    bx0, by0 = max(0, x), max(0, y)
    bx1, by1 = min(W, x + w), min(H, y + h)
    if bx0 >= bx1 or by0 >= by1:
        return float("nan")
    m = band_px + 5
    y0, y1 = max(0, by0 - m), min(H, by1 + m)
    x0, x1 = max(0, bx0 - m), min(W, bx1 + m)
    a = maps.a_norm[y0:y1, x0:x1]
    paper_line = maps.paper[by0:by1, bx0:bx1]
    a_line = maps.a_norm[by0:by1, bx0:bx1][paper_line]
    a_line = a_line[np.isfinite(a_line)]
    if a_line.size < 20:
        return float("nan")
    mid = (np.percentile(a_line, 5) + np.percentile(a_line, 95)) / 2.0
    dark = (a < mid).astype(np.uint8)
    dist = cv2.distanceTransform(dark, cv2.DIST_L2, 5)
    sel = np.zeros_like(dark, dtype=bool)
    sel[by0 - y0 : by1 - y0, bx0 - x0 : bx1 - x0] = True
    sel &= (dark == 1) & (dist <= band_px) & maps.paper[y0:y1, x0:x1]
    if sel.sum() < 10:
        return float("nan")
    bt = maps.b_true[y0:y1, x0:x1][sel]
    bh = b_hat[y0:y1, x0:x1][sel].astype(np.float64, copy=False)
    rel = (bh - bt) / np.maximum(bt, 1.0)
    rel = rel[np.isfinite(rel)]
    if rel.size < 10:
        return float("nan")
    return float(np.median(rel) - lit_offset)


def lit_offset(b_hat: np.ndarray, maps: IlluminationMaps, shadow_mask: np.ndarray) -> float:
    if b_hat.shape != maps.b_true.shape or shadow_mask.shape != maps.paper.shape:
        raise ValueError("Bản đồ nền, chiếu sáng và mặt nạ phải cùng kích thước.")
    mask_u8 = (shadow_mask != 0).astype(np.uint8)
    far_lit = maps.paper & (cv2.dilate(mask_u8, np.ones((61, 61), np.uint8)) == 0)
    if far_lit.sum() < 100:
        far_lit = maps.paper & (maps.a_norm > 0.95)
    if not far_lit.any():
        return float("nan")
    bt = maps.b_true[far_lit]
    bh = b_hat[far_lit].astype(np.float64, copy=False)
    rel = (bh - bt) / np.maximum(bt, 1.0)
    rel = rel[np.isfinite(rel)]
    if not rel.size:
        return float("nan")
    return float(np.median(rel))


def noise_sigma(img: np.ndarray, region: np.ndarray) -> float:
    if img.ndim != 2 or img.shape != region.shape:
        raise ValueError("Ảnh và vùng mặt nạ phải là mảng 2D cùng kích thước.")
    if not img.size:
        return float("nan")
    mask = np.asarray(region, dtype=bool)
    if int(mask.sum()) <= 50:
        return float("nan")
    img_f = img.astype(np.float64)
    lap = img_f - gaussian_filter(img_f, 1.0)
    v = lap[mask]
    v = v[np.isfinite(v)]
    if v.size <= 50:
        return float("nan")
    impulse = np.zeros((9, 9))
    impulse[4, 4] = 1.0
    gain = float(np.linalg.norm(impulse - gaussian_filter(impulse, 1.0, mode="constant")))
    return float(1.4826 * np.median(np.abs(v - np.median(v))) / gain)
