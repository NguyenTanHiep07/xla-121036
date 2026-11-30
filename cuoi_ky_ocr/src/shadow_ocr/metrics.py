from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer_counts(preds: Sequence[str], refs: Sequence[str]) -> tuple[list[int], int]:
    distances: list[int] = []
    total = 0
    for p, r in zip(preds, refs, strict=True):
        distances.append(levenshtein(p, r))
        total += len(r)
    if total == 0:
        raise ValueError("CER cần ít nhất một ký tự tham chiếu.")
    return distances, total


def corpus_cer(preds: Sequence[str], refs: Sequence[str]) -> float:
    distances, total = cer_counts(preds, refs)
    return sum(distances) / total


def bootstrap_ci_by_group(
    values: np.ndarray, weights: np.ndarray, groups: np.ndarray, n_boot: int = 2000, seed: int = 121036
) -> tuple[float, float]:
    if values.ndim != 1 or values.shape != weights.shape or values.shape != groups.shape or not values.size:
        raise ValueError("Số lỗi, số ký tự và mã cảnh phải là ba dãy cùng độ dài khác 0.")
    if (
        isinstance(n_boot, bool)
        or not isinstance(n_boot, (int, np.integer))
        or n_boot < 1
        or (weights <= 0).any()
        or not np.isfinite(weights).all()
        or not np.isfinite(values).all()
    ):
        raise ValueError("Bootstrap cần dữ liệu hữu hạn, số ký tự và số lượt lấy mẫu dương.")
    if np.issubdtype(groups.dtype, np.floating) and not np.isfinite(groups).all():
        raise ValueError("Mã cảnh không được chứa NaN hoặc Inf.")
    if groups.dtype == object and any(g is None or (isinstance(g, float) and not np.isfinite(g)) for g in groups):
        raise ValueError("Mã cảnh không được chứa None, NaN hoặc Inf.")
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_by_g = {g: np.flatnonzero(groups == g) for g in uniq}
    stats = []
    for _ in range(int(n_boot)):
        pick = np.concatenate([idx_by_g[g] for g in rng.choice(uniq, size=len(uniq), replace=True)])
        stats.append(float(np.sum(values[pick]) / np.sum(weights[pick])))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)
