from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from shadow_ocr.baselines import division_normalize, ensure_gray_uint8


def morph_bilateral(
    gray: np.ndarray,
    kernel: int = 11,
    sigma_color: float = 40.0,
    sigma_space: float = 15.0,
    l_ref: float = 235.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    g = ensure_gray_uint8(gray)
    k = max(3, int(kernel) | 1)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed = cv2.morphologyEx(g, cv2.MORPH_CLOSE, se)
    b_hat = cv2.bilateralFilter(closed, d=k, sigmaColor=float(sigma_color), sigmaSpace=float(sigma_space))
    b_hat_f = b_hat.astype(np.float64)
    return division_normalize(g, b_hat_f, l_ref), b_hat_f, {"closed": closed}


def retinex(
    gray: np.ndarray, sigmas: tuple[float, ...] = (8.0, 20.0, 40.0), l_ref: float = 235.0
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    g = ensure_gray_uint8(gray).astype(np.float64)
    log_l = np.mean([np.log(gaussian_filter(g, s) + 1.0) for s in sigmas], axis=0)
    b_hat = np.exp(log_l) - 1.0
    scale = float(np.percentile(g / np.maximum(b_hat, 1.0), 90))
    b_hat = b_hat * scale
    return division_normalize(g.astype(np.uint8), b_hat, l_ref), b_hat, {}


def clahe(gray: np.ndarray, clip: float = 2.5, tiles: int = 8) -> tuple[np.ndarray, None, dict[str, np.ndarray]]:
    op = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(int(tiles), int(tiles)))
    return op.apply(ensure_gray_uint8(gray)), None, {}
