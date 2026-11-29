from __future__ import annotations

import numpy as np
from scipy.ndimage import percentile_filter
from skimage.filters import rank


def ensure_gray_uint8(img: np.ndarray) -> np.ndarray:
    if img.ndim != 2 or img.size == 0:
        raise ValueError(f"Cần ảnh xám 2 chiều khác rỗng, nhận shape={img.shape}.")
    if img.dtype == np.uint8:
        return img
    return np.clip(np.round(np.nan_to_num(img.astype(np.float64))), 0, 255).astype(np.uint8)


def integral_image(img: np.ndarray) -> np.ndarray:
    s = np.zeros((img.shape[0] + 1, img.shape[1] + 1), dtype=np.float64)
    s[1:, 1:] = np.cumsum(np.cumsum(img.astype(np.float64), axis=0), axis=1)
    return s


def local_mean_std(img: np.ndarray, radius: int) -> tuple[np.ndarray, np.ndarray]:
    if img.ndim != 2 or img.size == 0:
        raise ValueError(f"Cần ảnh xám 2 chiều khác rỗng, nhận shape={img.shape}.")
    r = int(radius)
    if r < 0:
        raise ValueError(f"Bán kính cửa sổ phải không âm, nhận {radius}.")
    h, w = img.shape
    padded = np.pad(img.astype(np.float64), r, mode="edge")
    s1 = integral_image(padded)
    s2 = integral_image(padded * padded)
    k = 2 * r + 1

    def box(s: np.ndarray) -> np.ndarray:
        return s[k : k + h, k : k + w] - s[0:h, k : k + w] - s[k : k + h, 0:w] + s[0:h, 0:w]

    area = float(k * k)
    mean = box(s1) / area
    var = np.maximum(box(s2) / area - mean * mean, 0.0)
    return mean, np.sqrt(var)


def otsu_threshold(img: np.ndarray) -> int:
    hist = np.bincount(ensure_gray_uint8(img).ravel(), minlength=256).astype(np.float64)
    p = hist / max(hist.sum(), 1.0)
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    denom = omega * (1.0 - omega)
    sigma_b2 = np.where(denom > 1e-12, (mu[-1] * omega - mu) ** 2 / np.maximum(denom, 1e-12), 0.0)
    return int(np.argmax(sigma_b2))


def sliding_percentile(img: np.ndarray, size: int | tuple[int, int], q: float) -> np.ndarray:
    if img.ndim != 2 or img.size == 0:
        raise ValueError(f"Cần ảnh xám 2 chiều khác rỗng, nhận shape={img.shape}.")
    if not 0 <= float(q) <= 100:
        raise ValueError(f"Phân vị q phải thuộc [0, 100], nhận {q}.")
    h, w = (int(size), int(size)) if isinstance(size, int) else (int(size[0]), int(size[1]))
    if h < 1 or w < 1:
        raise ValueError(f"Kích thước cửa sổ phải dương, nhận {size}.")
    if img.dtype != np.uint8:
        return percentile_filter(img.astype(np.float64), percentile=float(q), size=(h, w), mode="reflect")
    # Match scipy's zero-based rank and reflect boundary, including even windows.
    k = min(int(h * w * q / 100), h * w - 1)
    pad = ((h // 2, (h - 1) // 2), (w // 2, (w - 1) // 2))
    padded = np.pad(img, pad, mode="symmetric")
    result = rank.percentile(padded, np.ones((h, w), np.uint8), p0=(k + 0.5) / (h * w))  # pyright: ignore[reportArgumentType]  # p0 is a fraction in [0, 1].
    return result[h // 2:h // 2 + img.shape[0], w // 2:w // 2 + img.shape[1]].astype(np.float64)


def division_normalize(gray: np.ndarray, l_hat: np.ndarray, l_ref: float = 235.0) -> np.ndarray:
    out = gray.astype(np.float64) / np.maximum(l_hat, 1.0) * float(l_ref)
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
    mean, std = local_mean_std(g, radius)
    thr = mean * (1.0 + k * (std / r_dyn - 1.0))
    out = np.where(g.astype(np.float64) < thr, 0, 255).astype(np.uint8)
    return out, None, {"sauvola_threshold": np.clip(thr, 0, 255).astype(np.uint8)}


def b3_fixed_window(
    gray: np.ndarray, window: int = 39, q: float = 90.0, l_ref: float = 235.0
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    g = ensure_gray_uint8(gray)
    w = int(window) | 1
    l_hat = sliding_percentile(g, w, q)
    return division_normalize(g, l_hat, l_ref), l_hat, {}
