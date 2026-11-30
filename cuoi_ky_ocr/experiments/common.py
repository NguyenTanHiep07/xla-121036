from __future__ import annotations

import copy
import os
import zlib
import time
from collections import defaultdict
from collections.abc import Hashable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from shadow_ocr import ocr
from shadow_ocr.dataset import MANIFEST_FILE, PROJECT_ROOT, list_pairs, load_pair
from shadow_ocr.methods import build_methods, load_config
from shadow_ocr.metrics import bootstrap_ci_by_group, corpus_cer, levenshtein
from shadow_ocr.physics import boundary_geometry, dark_side_bias, illumination_maps, line_shadow_stats, lit_offset

OUT = PROJECT_ROOT / "outputs"
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"
LOCKED_CONFIG = OUT / "e2_params" / "locked_config.yaml"

TIERS = [("T1_nhe", 0.15, 0.35), ("T2_vua", 0.35, 0.50), ("T3_nang", 0.50, 1.01)]
TIER_ORDER = ["lit", "inside", "T1_nhe", "T2_vua", "T3_nang"]


def tier_of(row: pd.Series) -> str:
    if row["category"] != "boundary":
        return str(row["category"])
    for name, lo, hi in TIERS:
        if lo <= float(row["C"]) < hi:
            return name
    return "other"


def load_manifest(split: str | None = None) -> pd.DataFrame:
    df = pd.read_csv(
        MANIFEST_FILE,
        dtype={"doc_id": str, "image_id": str, "ref_text": str},
        keep_default_na=False,
        na_values={k: [""] for k in ("penumbra_px", "angle_deg", "angle_coherence")},
    )
    df["tier"] = df.apply(tier_of, axis=1)
    return df if split is None else df[df["split"] == split].reset_index(drop=True)


def load_locked_config() -> dict[str, Any]:
    if not LOCKED_CONFIG.exists():
        raise FileNotFoundError(f"Chưa có {LOCKED_CONFIG}. Chạy E2 trên dev trước: python experiments/e2_params.py")
    return load_config(LOCKED_CONFIG)


def degrade(s: np.ndarray, a_norm: np.ndarray, spec: dict[str, float], noise_ab: tuple[float, float], seed: int) -> np.ndarray:
    a = np.clip(a_norm, 0.02, 1.5)
    f = np.ones_like(a)
    if spec.get("gamma", 1.0) != 1.0:
        f = f * np.power(np.minimum(a, 1.0), float(spec["gamma"]) - 1.0)
    if spec.get("blur", 0.0) > 0:
        f = f * gaussian_filter(a, float(spec["blur"])) / a
    s_f = s.astype(np.float64)
    out = s_f * f
    A, B = noise_ab
    add_var = np.maximum(A * out + B - (f**2) * (A * s_f + B), 0.0)
    rng = np.random.default_rng(seed)
    out = out + rng.normal(size=out.shape) * np.sqrt(add_var)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def _job(args: tuple) -> list[dict[str, Any]]:
    cv2.setNumThreads(1)
    image_id, rotation, lines, specs, degrade_spec, noise_ab = args
    pair = next(p for p in list_pairs() if p.image_id == image_id)
    s, g, mask = load_pair(pair, rotation)
    if degrade_spec:
        maps0 = illumination_maps(s, g, mask)
        s = degrade(s, maps0.a_norm, degrade_spec, noise_ab, seed=zlib.crc32(image_id.encode()))
    maps = illumination_maps(s, g, mask)
    run_stats = {}
    for ln in lines:
        box = (int(ln["x"]), int(ln["y"]), int(ln["w"]), int(ln["h"]))
        st = line_shadow_stats(maps, box)
        pen = boundary_geometry(maps.a_norm, box)[0] if ln["category"] == "boundary" else np.nan
        run_stats[ln["line_id"]] = (st["C"], pen)
    records = []
    for label, method_name, cfg in specs:
        fn = build_methods(cfg)[method_name]
        t0 = time.perf_counter()
        out, b_hat, _ = fn(s)
        ms = (time.perf_counter() - t0) * 1000.0
        off = lit_offset(b_hat, maps, mask) if b_hat is not None else np.nan
        crops = [out[r["y"]:r["y"] + r["h"], r["x"]:r["x"] + r["w"]] for r in lines]
        for ln, pred in zip(lines, ocr.read_lines(crops), strict=True):
            box = (int(ln["x"]), int(ln["y"]), int(ln["w"]), int(ln["h"]))
            ref = str(ln["ref_text"])
            bias = dark_side_bias(b_hat, maps, box, off) if (b_hat is not None and ln["category"] == "boundary") else np.nan
            records.append(
                {
                    "line_id": ln["line_id"],
                    "method": label,
                    "pred": pred,
                    "dist": levenshtein(pred, ref),
                    "n_ref": len(ref),
                    "exact": int(pred == ref),
                    "dark_bias": bias,
                    "page_ms": ms,
                    "C_run": run_stats[ln["line_id"]][0],
                    "penumbra_run": run_stats[ln["line_id"]][1],
                }
            )
    return records


def run_methods(
    lines: pd.DataFrame,
    specs: list[tuple[str, str, dict[str, Any]]],
    degrade_spec: dict[str, float] | None = None,
    noise_ab: tuple[float, float] = (0.0, 0.0),
    workers: int | None = None,
) -> pd.DataFrame:
    by_img: dict[tuple[str, int], list[dict[Hashable, Any]]] = defaultdict(list)
    for r in lines.to_dict("records"):
        by_img[(r["image_id"], int(r["rotation"]))].append(r)
    jobs = [(img, rot, lns, specs, degrade_spec, noise_ab) for (img, rot), lns in sorted(by_img.items())]
    if workers is None:
        workers = int(os.environ.get("OCR_WORKERS", min(4, os.cpu_count() or 1)))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_job, jobs))
    df = pd.DataFrame([r for rr in res for r in rr])
    return df.merge(lines, on="line_id", how="left")


def with_overrides(cfg: dict[str, Any], method_key: str, **kw: Any) -> dict[str, Any]:
    c = copy.deepcopy(cfg)
    c[method_key].update(kw)
    return c


def summarize(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(by, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        lo, hi = bootstrap_ci_by_group(g["dist"].to_numpy(float), g["n_ref"].to_numpy(float), g["doc_id"].to_numpy())
        rows.append(
            {
                **dict(zip(by, key)),
                "n_dong": len(g),
                "n_tai_lieu": g["doc_id"].nunique(),
                "n_anh": g["image_id"].nunique(),
                "CER_%": 100 * corpus_cer(g["pred"].fillna("").astype(str).tolist(), g["ref_text"].astype(str).tolist()),
                "CER_CI95_%": f"[{100 * lo:.1f}, {100 * hi:.1f}]",
                "dong_dung_%": 100 * g["exact"].mean(),
                "lech_nen_toi_%": 100 * g["dark_bias"].median() if g["dark_bias"].notna().any() else np.nan,
                "ms_trang": g.drop_duplicates(["method", "image_id"] if "method" in g.columns else "image_id")["page_ms"].median(),
            }
        )
    return pd.DataFrame(rows)


def write_table(df: pd.DataFrame, path: Path, title: str = "") -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path.with_suffix(".csv"), index=False)
    return (f"### {title}\n\n" if title else "") + df.to_markdown(index=False, floatfmt=".2f") + "\n"
