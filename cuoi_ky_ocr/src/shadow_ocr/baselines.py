from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import percentile_filter
from skimage.filters import rank


def _as_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"Tham số {name} phải là số nguyên, nhận bool.")
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)) and np.isfinite(value) and float(value).is_integer():
        return int(value)
    raise ValueError(f"Tham số {name} phải là số nguyên, nhận {value!r}.")


def _as_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"Tham số {name} phải là số thực hữu hạn, nhận bool.")
    val = float(value)
    if not np.isfinite(val):
        raise ValueError(f"Tham số {name} phải hữu hạn, nhận {value!r}.")
    return val


def _validate_2d_array(img: np.ndarray, *, require_finite: bool = False) -> np.ndarray:
    if not isinstance(img, np.ndarray) or img.ndim != 2 or img.size == 0:
        shape = getattr(img, "shape", type(img))
        raise ValueError(f"Cần ảnh xám 2 chiều khác rỗng, nhận shape={shape}.")
    if np.iscomplexobj(img) or (not np.issubdtype(img.dtype, np.number) and img.dtype != np.bool_):
        raise ValueError(f"Cần mảng số 2 chiều hợp lệ, nhận dtype={img.dtype}.")
    if not require_finite:
        return img
    arr = img.astype(np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("Ảnh đầu vào phải hữu hạn, không chứa NaN hoặc Inf.")
    return arr


def ensure_gray_uint8(img: np.ndarray) -> np.ndarray:
    arr = _validate_2d_array(img)
    if arr.dtype == np.uint8:
        return arr
    return np.clip(np.round(np.nan_to_num(arr.astype(np.float64))), 0, 255).astype(np.uint8)


def integral_image(img: np.ndarray) -> np.ndarray:
    arr = _validate_2d_array(img, require_finite=True)
    s = np.zeros((arr.shape[0] + 1, arr.shape[1] + 1), dtype=np.float64)
    s[1:, 1:] = np.cumsum(np.cumsum(arr, axis=0), axis=1)
    return s


def local_mean_std(img: np.ndarray, radius: int) -> tuple[np.ndarray, np.ndarray]:
    img_f = _validate_2d_array(img, require_finite=True)
    r = _as_int(radius, "radius")
    if r < 0:
        raise ValueError(f"Bán kính cửa sổ phải không âm, nhận {radius}.")
    if r == 0 or float(np.max(img_f)) == float(np.min(img_f)):
        return img_f.copy(), np.zeros_like(img_f)
    h, w = img_f.shape
    max_abs = float(np.max(np.abs(img_f)))
    scale = max_abs if max_abs > 1e140 else 1.0
    scaled = img_f / scale if scale != 1.0 else img_f
    mu0 = (
        float(np.round(np.mean(scaled)))
        if np.issubdtype(img.dtype, np.integer) and scale == 1.0
        else float(np.mean(scaled))
    )
    diff = scaled - mu0
    padded = np.pad(diff, r, mode="edge")
    s1 = integral_image(padded)
    s2 = integral_image(padded * padded)
    k = 2 * r + 1

    def box(s: np.ndarray) -> np.ndarray:
        return s[k : k + h, k : k + w] - s[0:h, k : k + w] - s[k : k + h, 0:w] + s[0:h, 0:w]

    area = float(k * k)
    dmean = box(s1) / area
    mean = (mu0 + dmean) * scale
    var = np.maximum(box(s2) / area - dmean * dmean, 0.0)
    return mean, np.sqrt(var) * scale


def otsu_threshold(img: np.ndarray) -> int:
    hist = np.bincount(ensure_gray_uint8(img).ravel(), minlength=256).astype(np.float64)
    c0 = np.cumsum(hist)
    total = float(c0[-1])
    c1 = total - c0
    valid = (c0 > 0) & (c1 > 0)
    if not valid.any():
        return 0
    m0 = np.cumsum(hist * np.arange(256, dtype=np.float64))
    num = m0[-1] * c0 - total * m0
    sigma_b2 = np.where(valid, (num * num) / np.where(valid, c0 * c1, 1.0), 0.0)
    return int(np.argmax(sigma_b2))


def sliding_percentile(img: np.ndarray, size: int | np.integer[Any] | tuple[int, int], q: float) -> np.ndarray:
    arr = _validate_2d_array(img)
    q_f = _as_finite_float(q, "q")
    if not 0.0 <= q_f <= 100.0:
        raise ValueError(f"Phân vị q phải thuộc [0, 100], nhận {q}.")
    if isinstance(size, (int, np.integer)) and not isinstance(size, bool):
        h = w = int(size)
    elif isinstance(size, (tuple, list)) and len(size) == 2:
        h = _as_int(size[0], "size[0]")
        w = _as_int(size[1], "size[1]")
    else:
        raise ValueError(f"Kích thước cửa sổ phải là số nguyên hoặc cặp (h, w), nhận {size!r}.")
    if h < 1 or w < 1:
        raise ValueError(f"Kích thước cửa sổ phải dương, nhận {size}.")
    if arr.dtype != np.uint8:
        img_f = _validate_2d_array(arr, require_finite=True)
        if h == 1 and w == 1:
            return img_f.copy()
        pad = ((h // 2, (h - 1) // 2), (w // 2, (w - 1) // 2))
        padded_f = np.pad(img_f, pad, mode="symmetric")
        result_f = percentile_filter(padded_f, percentile=q_f, size=(h, w), mode="nearest")
        return result_f[h // 2 : h // 2 + arr.shape[0], w // 2 : w // 2 + arr.shape[1]].astype(np.float64)
    if h == 1 and w == 1:
        return arr.astype(np.float64).copy()
    k = min(int(h * w * q_f / 100.0), h * w - 1)
    pad = ((h // 2, (h - 1) // 2), (w // 2, (w - 1) // 2))
    padded = np.ascontiguousarray(np.pad(arr, pad, mode="symmetric"))
    pct_fn: Any = rank.percentile
    result = pct_fn(padded, np.ones((h, w), np.uint8), p0=(k + 0.5) / (h * w))
    return result[h // 2 : h // 2 + arr.shape[0], w // 2 : w // 2 + arr.shape[1]].astype(np.float64)


def division_normalize(gray: np.ndarray, l_hat: np.ndarray, l_ref: float = 235.0) -> np.ndarray:
    gray_f = _validate_2d_array(gray, require_finite=True)
    bg_f = _validate_2d_array(l_hat, require_finite=True)
    if gray_f.shape != bg_f.shape:
        raise ValueError(f"Ảnh và nền phải cùng kích thước, nhận {gray_f.shape} và {bg_f.shape}.")
    l_ref_f = _as_finite_float(l_ref, "l_ref")
    if l_ref_f <= 0.0:
        raise ValueError(f"Mức nền mục tiêu l_ref phải dương, nhận {l_ref}.")
    out = gray_f / np.maximum(bg_f, 1.0) * l_ref_f
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def b0_raw(gray: np.ndarray) -> tuple[np.ndarray, None, dict[str, np.ndarray]]:
    return ensure_gray_uint8(gray).copy(), None, {}


def b1_otsu(gray: np.ndarray) -> tuple[np.ndarray, None, dict[str, np.ndarray]]:
    g = ensure_gray_uint8(gray)
    t = otsu_threshold(g)
    return np.where(g <= t, 0, 255).astype(np.uint8), None, {}


def b2_sauvola(
    gray: np.ndarray, radius: int = 15, k: float = 0.2, r_dyn: float = 128.0
) -> tuple[np.ndarray, None, dict[str, np.ndarray]]:
    g = ensure_gray_uint8(gray)
    k_f = _as_finite_float(k, "k")
    if k_f < 0.0:
        raise ValueError(f"Tham số k của Sauvola phải không âm, nhận {k}.")
    r_dyn_f = _as_finite_float(r_dyn, "r_dyn")
    if r_dyn_f <= 0.0:
        raise ValueError(f"Phạm vi động R của Sauvola phải dương, nhận {r_dyn}.")
    mean, std = local_mean_std(g, radius)
    thr = mean * (1.0 + k_f * (std / r_dyn_f - 1.0))
    out = np.where(g.astype(np.float64) < thr, 0, 255).astype(np.uint8)
    return out, None, {"sauvola_threshold": np.clip(thr, 0, 255).astype(np.uint8)}


def b3_fixed_window(
    gray: np.ndarray, window: int = 39, q: float = 90.0, l_ref: float = 235.0
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    g = ensure_gray_uint8(gray)
    win = _as_int(window, "window")
    if win < 1:
        raise ValueError(f"Kích thước cửa sổ phải dương, nhận {window}.")
    w = win | 1
    l_hat = sliding_percentile(g, w, q)
    return division_normalize(g, l_hat, l_ref), l_hat, {}
