from __future__ import annotations

import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parents[1])]

import numpy as np
import yaml
from scipy.optimize import nnls

from experiments.common import OUT, load_manifest
from shadow_ocr.dataset import list_pairs, load_pair
from shadow_ocr.physics import illumination_maps, noise_sigma


def fit_noise_model(level: np.ndarray, variance: np.ndarray) -> tuple[float, float]:
    """Fit Var(noise | L) = A * L + B with nonnegative shot and read variances."""
    design = np.column_stack((level, np.ones_like(level)))
    (slope, intercept), _ = nnls(design, variance)
    return float(slope), float(intercept)


def main() -> None:
    dev = load_manifest("dev")
    pairs = {p.image_id: p for p in list_pairs()}
    pts, contrasts, papers = [], [], []
    for img_id, grp in dev.groupby("image_id"):
        s, g, mask = load_pair(pairs[str(img_id)], int(grp["rotation"].iloc[0]))
        maps = illumination_maps(s, g, mask)
        for region in (maps.paper & (maps.a_norm > 0.95), maps.paper & (maps.a_norm < 0.7)):
            if region.sum() > 2000:
                sig = noise_sigma(s, region)
                pts.append((float(np.median(s[region])), sig**2))
        for x, y, w, h in grp[["x", "y", "w", "h"]].to_numpy(dtype=int):
            crop = g[y:y + h, x:x + w].astype(float)
            contrasts.append(np.percentile(crop, 90) - np.percentile(crop, 5))
            papers.append(np.percentile(crop, 90))
    lv, var = np.array(pts).T
    A, B = fit_noise_model(lv, var)
    out = {
        "noise_A": round(A, 4),
        "noise_B": round(B, 3),
        "n_noise_points": len(pts),
        "ink_contrast_median": round(float(np.median(contrasts)), 1),
        "paper_level_median": round(float(np.median(papers)), 1),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "calibration_dev.yaml").write_text(yaml.safe_dump(out, allow_unicode=True), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
