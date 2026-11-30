from __future__ import annotations

from collections.abc import Iterable, Sequence

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from shadow_ocr.baselines import _as_finite_float, _as_int, division_normalize, ensure_gray_uint8


def morph_bilateral(
    gray: np.ndarray,
    kernel: int = 11,
    sigma_color: float = 40.0,
    sigma_space: float = 15.0,
    l_ref: float = 235.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    g = np.ascontiguousarray(ensure_gray_uint8(gray))
    k_in = _as_int(kernel, "kernel")
    if k_in < 1:
        raise ValueError(f"Kích thước nhân hình thái phải dương, nhận {kernel}.")
    sc = _as_finite_float(sigma_color, "sigma_color")
    ss = _as_finite_float(sigma_space, "sigma_space")
    if sc <= 0.0 or ss <= 0.0:
        raise ValueError(f"sigma_color và sigma_space phải dương, nhận {sigma_color}, {sigma_space}.")
    k = max(3, k_in | 1)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed = cv2.morphologyEx(g, cv2.MORPH_CLOSE, se)
    b_hat = cv2.bilateralFilter(closed, d=k, sigmaColor=sc, sigmaSpace=ss)
    b_hat_f = b_hat.astype(np.float64)
    return division_normalize(g, b_hat_f, l_ref), b_hat_f, {"closed": closed}


def retinex(
    gray: np.ndarray, sigmas: Sequence[float] = (8.0, 20.0, 40.0), l_ref: float = 235.0
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    g_u8 = ensure_gray_uint8(gray)
    if isinstance(sigmas, (str, bytes)) or not isinstance(sigmas, Iterable):
        raise ValueError(f"sigmas của Retinex phải là dãy các số dương, nhận {sigmas!r}.")
    s_vals = [_as_finite_float(s, "sigma") for s in sigmas]
    if not s_vals or any(s <= 0.0 for s in s_vals):
        raise ValueError(f"sigmas của Retinex phải là dãy khác rỗng gồm các số dương, nhận {sigmas!r}.")
    g = g_u8.astype(np.float64)
    log_l = np.mean([np.log(gaussian_filter(g, s) + 1.0) for s in s_vals], axis=0)
    b_hat = np.exp(log_l) - 1.0
    scale = float(np.percentile(g / np.maximum(b_hat, 1.0), 90))
    b_hat = b_hat * scale
    return division_normalize(g_u8, b_hat, l_ref), b_hat, {}


def clahe(gray: np.ndarray, clip: float = 2.5, tiles: int = 8) -> tuple[np.ndarray, None, dict[str, np.ndarray]]:
    g = np.ascontiguousarray(ensure_gray_uint8(gray))
    clip_f = _as_finite_float(clip, "clip")
    if clip_f < 0.0:
        raise ValueError(f"Ngưỡng cắt clip của CLAHE phải không âm, nhận {clip}.")
    tiles_i = _as_int(tiles, "tiles")
    if tiles_i < 1:
        raise ValueError(f"Số ô chia lưới tiles của CLAHE phải dương, nhận {tiles}.")
    op = cv2.createCLAHE(clipLimit=clip_f, tileGridSize=(tiles_i, tiles_i))
    return op.apply(g), None, {}
