from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter

from shadow_ocr.baselines import division_normalize, ensure_gray_uint8, sliding_percentile

DEFAULT_P_PARAMS: dict[str, Any] = {
    "w_large": 39,
    "w_small": 17,
    "q": 90.0,
    "q_probe": 72.0,
    "probe_window": 21,
    "probe_sigma": 2.5,
    "tau_low": 0.9,
    "tau_high": 2.4,
    "peak_guard": 0.75,
    "l_ref": 235.0,
}


def critical_angle_deg(q: float) -> float:
    return float(np.degrees(np.arctan(4.0 * (1.0 - q / 100.0))))


def directional_half_window(gray_f: np.ndarray, w_small: int, q: float) -> np.ndarray:
    h, w = gray_f.shape
    r = max(2, int(w_small) // 2)
    half = r + 1
    c = half // 2
    pad = np.pad(gray_f, r, mode="reflect")
    pf_h = sliding_percentile(pad, (2 * r + 1, half), q)
    pf_v = sliding_percentile(pad, (half, 2 * r + 1), q)
    left = pf_h[r : r + h, c : c + w]
    right = pf_h[r : r + h, r + c : r + c + w]
    top = pf_v[c : c + h, r : r + w]
    bottom = pf_v[r + c : r + c + h, r : r + w]
    return np.min(np.stack([left, right, top, bottom]), axis=0)


def estimate_background_p(
    gray: np.ndarray,
    params: dict[str, Any] | None = None,
    use_half_window: bool = True,
    use_switch: bool = True,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    p = {**DEFAULT_P_PARAMS, **(params or {})}
    g = ensure_gray_uint8(gray)
    w_large = int(p["w_large"]) | 1
    w_small = min(int(p["w_small"]) | 1, w_large)
    q = float(p["q"])

    l_large = sliding_percentile(g, w_large, q)
    inter: dict[str, np.ndarray] = {"1_L_large": l_large}
    if not use_switch:
        return l_large, inter

    if use_half_window:
        l_small = directional_half_window(g, w_small, q)
        peak = directional_half_window(g, w_small, 98.0)
    else:
        l_small = sliding_percentile(g, w_small, q)
        peak = sliding_percentile(g, w_small, 98.0)
    l_small = gaussian_filter(l_small, 1.1)
    peak = gaussian_filter(peak, 1.1)
    l_small = np.maximum(l_small, float(p["peak_guard"]) * peak)
    inter["2_L_small"] = l_small

    probe = sliding_percentile(g, int(p["probe_window"]) | 1, float(p["q_probe"]))
    probe = gaussian_filter(probe, float(p["probe_sigma"]))
    gx = cv2.Sobel(probe, cv2.CV_64F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(probe, cv2.CV_64F, 0, 1, ksize=3) / 8.0
    grad = np.hypot(gx, gy)
    span = max(float(p["tau_high"]) - float(p["tau_low"]), 1e-6)
    raw = np.clip((grad - float(p["tau_low"])) / span, 0.0, 1.0)
    weight = np.clip(gaussian_filter(maximum_filter(raw, size=w_large, mode="nearest"), 2.5), 0.0, 1.0)
    inter["3_boundary_grad"] = grad
    inter["3_switch_weight"] = weight * 255.0

    b_hat = (1.0 - weight) * l_large + weight * l_small
    inter["4_B_hat"] = b_hat
    return b_hat, inter


def p_method(
    gray: np.ndarray,
    params: dict[str, Any] | None = None,
    use_half_window: bool = True,
    use_switch: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    p = {**DEFAULT_P_PARAMS, **(params or {})}
    g = ensure_gray_uint8(gray)
    b_hat, inter = estimate_background_p(g, p, use_half_window, use_switch)
    return division_normalize(g, b_hat, float(p["l_ref"])), b_hat, inter
