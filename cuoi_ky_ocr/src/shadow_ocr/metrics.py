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
    distances = [levenshtein(p, r) for p, r in zip(preds, refs, strict=True)]
    total = sum(len(r) for r in refs)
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
    if (weights <= 0).any() or not np.isfinite(weights).all() or not np.isfinite(values).all() or n_boot < 1:
        raise ValueError("Bootstrap cần dữ liệu hữu hạn, số ký tự và số lượt lấy mẫu dương.")
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_by_g = {g: np.flatnonzero(groups == g) for g in uniq}
    stats = []
    for _ in range(n_boot):
        pick = np.concatenate([idx_by_g[g] for g in rng.choice(uniq, size=len(uniq), replace=True)])
        stats.append(float(np.sum(values[pick]) / np.sum(weights[pick])))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)
