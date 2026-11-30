from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter

from shadow_ocr.baselines import (
    _as_finite_float,
    _as_int,
    _validate_2d_array,
    division_normalize,
    ensure_gray_uint8,
    sliding_percentile,
)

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
    q_f = _as_finite_float(q, "q")
    if not 0.0 <= q_f <= 100.0:
        raise ValueError(f"Phân vị q phải thuộc [0, 100], nhận {q}.")
    return float(np.degrees(np.arctan(4.0 * (1.0 - q_f / 100.0))))


def directional_half_window(gray_f: np.ndarray, w_small: int, q: float) -> np.ndarray:
    arr = _validate_2d_array(gray_f)
    if arr.dtype != np.uint8:
        arr = _validate_2d_array(arr, require_finite=True)
    w_val = _as_int(w_small, "w_small")
    if w_val < 1:
        raise ValueError(f"Kích thước cửa sổ w_small phải dương, nhận {w_small}.")
    h, w = arr.shape
    r = max(2, w_val // 2)
    half = r + 1
    c = half // 2
    pad = np.pad(arr, r, mode="reflect")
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
    if params is not None and not isinstance(params, dict):
        raise ValueError("Tham số params phải là dict hoặc None.")
    p = {**DEFAULT_P_PARAMS, **(params or {})}
    g = ensure_gray_uint8(gray)
    w_large_in = _as_int(p["w_large"], "w_large")
    w_small_in = _as_int(p["w_small"], "w_small")
    probe_win_in = _as_int(p["probe_window"], "probe_window")
    if w_large_in < 1 or w_small_in < 1 or probe_win_in < 1:
        raise ValueError("Các kích thước cửa sổ w_large, w_small và probe_window phải dương.")
    w_large = w_large_in | 1
    w_small = min(w_small_in | 1, w_large)
    probe_win = probe_win_in | 1
    q = _as_finite_float(p["q"], "q")
    q_probe = _as_finite_float(p["q_probe"], "q_probe")
    probe_sigma = _as_finite_float(p["probe_sigma"], "probe_sigma")
    if probe_sigma < 0.0:
        raise ValueError(f"Độ lệch chuẩn probe_sigma phải không âm, nhận {probe_sigma}.")
    peak_guard = _as_finite_float(p["peak_guard"], "peak_guard")
    if peak_guard < 0.0:
        raise ValueError(f"Hệ số peak_guard phải không âm, nhận {peak_guard}.")
    tau_low = _as_finite_float(p["tau_low"], "tau_low")
    tau_high = _as_finite_float(p["tau_high"], "tau_high")
    if tau_high < tau_low:
        raise ValueError(f"Ngưỡng gradient phải thỏa tau_high >= tau_low, nhận {tau_low} > {tau_high}.")
    l_ref = _as_finite_float(p["l_ref"], "l_ref")
    if l_ref <= 0.0:
        raise ValueError(f"Mức nền mục tiêu l_ref phải dương, nhận {l_ref}.")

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
    l_small = np.maximum(l_small, peak_guard * peak)
    inter["2_L_small"] = l_small

    probe = sliding_percentile(g, probe_win, q_probe)
    probe = gaussian_filter(probe, probe_sigma)
    gx = cv2.Sobel(probe, cv2.CV_64F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(probe, cv2.CV_64F, 0, 1, ksize=3) / 8.0
    grad = np.hypot(gx, gy)
    if tau_high == tau_low:
        raw = (grad > tau_low).astype(np.float64)
    else:
        raw = np.clip((grad - tau_low) / (tau_high - tau_low), 0.0, 1.0)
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
    if params is not None and not isinstance(params, dict):
        raise ValueError("Tham số params phải là dict hoặc None.")
    p = {**DEFAULT_P_PARAMS, **(params or {})}
    g = ensure_gray_uint8(gray)
    b_hat, inter = estimate_background_p(g, p, use_half_window, use_switch)
    return division_normalize(g, b_hat, float(p["l_ref"])), b_hat, inter
