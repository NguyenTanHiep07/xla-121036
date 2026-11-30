from __future__ import annotations

import csv
import json
import os
import sys
import tempfile
import zlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pytesseract

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from shadow_ocr import ocr
from shadow_ocr.dataset import MANIFEST_FILE, ORIENTATION_FILE, PairPaths, list_pairs, load_pair, rotate
from shadow_ocr.physics import boundary_geometry, illumination_maps, line_shadow_stats

SEED = 121036
SHADOW_HI = 0.85
MAX_CONTROL_LINES = 3


def detect_orientation(gt_path: Path) -> int:
    cv2.setNumThreads(1)
    g = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise FileNotFoundError(gt_path)
    best_deg, best_score = 0, -1
    for deg in (0, 90, 180, 270):
        im = cv2.resize(rotate(g, deg), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        d = pytesseract.image_to_data(im, lang="eng", config="--psm 3", output_type=pytesseract.Output.DICT)
        score = sum(1 for c, t in zip(d["conf"], d["text"]) if t.strip() and float(c) > 80)
        if score > best_score:
            best_deg, best_score = deg, score
    return best_deg


def page_lines(g: np.ndarray) -> list[dict]:
    up = cv2.resize(g, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    d = pytesseract.image_to_data(up, lang="eng", config="--psm 3", output_type=pytesseract.Output.DICT)
    groups: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for i, t in enumerate(d["text"]):
        if t.strip() and float(d["conf"][i]) >= 0:
            groups[(d["block_num"][i], d["par_num"][i], d["line_num"][i])].append(i)
    lines = []
    for idx in groups.values():
        x0 = min(d["left"][i] for i in idx) // 2
        y0 = min(d["top"][i] for i in idx) // 2
        x1 = max(d["left"][i] + d["width"][i] for i in idx) // 2
        y1 = max(d["top"][i] + d["height"][i] for i in idx) // 2
        confs = [float(d["conf"][i]) for i in idx]
        lines.append(
            {
                "box": (x0, y0, x1 - x0, y1 - y0),
                "text": ocr.normalize_text(" ".join(d["text"][i] for i in idx)),
                "conf_mean": float(np.mean(confs)),
                "conf_min": float(np.min(confs)),
            }
        )
    return lines


def categorize(st: dict[str, float]) -> str:
    if not np.isfinite(st["C"]):
        return "other"
    if st["shadow_frac"] < 0.02 and st["a_lo"] > 0.85:
        return "lit"
    if st["shadow_frac"] > 0.97 and st["a_hi"] < SHADOW_HI:
        return "inside"
    if 0.03 <= st["shadow_frac"] <= 0.97 and st["C"] >= 0.15:
        return "boundary"
    return "other"


def process_image(args: tuple[PairPaths, int]) -> list[dict]:
    cv2.setNumThreads(1)
    p, deg = args
    s, g, mask = load_pair(p, deg)
    maps = illumination_maps(s, g, mask)
    rng = np.random.default_rng(zlib.crc32(p.image_id.encode()))
    rows, controls = [], defaultdict(list)
    H, W = g.shape
    for k, ln in enumerate(page_lines(g)):
        x, y, w, h = ln["box"]
        if len(ln["text"]) < 10 or ln["conf_mean"] < 85 or ln["conf_min"] < 60:
            continue
        if h < 7 or h > 60 or w < 40 or x < 2 or y < 2 or x + w > W - 2 or y + h > H - 2:
            continue
        alnum = sum(ch.isalnum() for ch in ln["text"]) / len(ln["text"])
        if alnum < 0.6:
            continue
        x0, y0, x1, y1 = max(0, x - 2), max(0, y - 2), min(W, x + w + 2), min(H, y + h + 2)
        box = (x0, y0, x1 - x0, y1 - y0)
        ref = ocr.read_line(g[y0:y1, x0:x1])
        if ref != ln["text"]:
            continue
        st = line_shadow_stats(maps, box)
        cat = categorize(st)
        if cat == "other":
            continue
        pen, ang, coh = boundary_geometry(maps.a_norm, box) if cat == "boundary" else (float("nan"), float("nan"), float("nan"))
        row = {
            "image_id": p.image_id,
            "doc_id": p.doc_id,
            "line_id": f"{p.image_id}_L{k:02d}",
            "rotation": deg,
            "x": box[0], "y": box[1], "w": box[2], "h": box[3],
            "category": cat,
            "C": round(st["C"], 4),
            "shadow_frac": round(st["shadow_frac"], 4),
            "a_lo": round(st["a_lo"], 4),
            "a_hi": round(st["a_hi"], 4),
            "penumbra_px": round(pen, 2) if cat == "boundary" and np.isfinite(pen) else "",
            "angle_deg": round(ang, 2) if cat == "boundary" and np.isfinite(ang) else "",
            "angle_coherence": round(coh, 3) if cat == "boundary" and np.isfinite(coh) else "",
            "gt_sharpness": round(float(cv2.Laplacian(g[y0:y1, x0:x1], cv2.CV_64F).var()), 1),
            "ref_conf": round(ln["conf_mean"], 1),
            "ref_text": ln["text"],
        }
        if cat == "boundary":
            rows.append(row)
        else:
            controls[cat].append(row)
    for cat, lst in controls.items():
        for i in rng.permutation(len(lst))[:MAX_CONTROL_LINES]:
            rows.append(lst[int(i)])
    return rows


def main() -> None:
    pairs = list_pairs()
    docs = sorted({p.doc_id for p in pairs})
    first_gt = {d: next(p.gt for p in pairs if p.doc_id == d) for d in docs}

    workers = int(os.environ.get("OCR_WORKERS", os.cpu_count() or 1))
    orient = (
        {k: int(v) for k, v in json.loads(ORIENTATION_FILE.read_text(encoding="utf-8")).items()}
        if ORIENTATION_FILE.exists()
        else {}
    )
    missing_docs = [d for d in docs if d not in orient]
    if missing_docs:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            orient.update(zip(missing_docs, ex.map(detect_orientation, [first_gt[d] for d in missing_docs])))
        ORIENTATION_FILE.write_text(json.dumps(orient, indent=1, sort_keys=True), encoding="utf-8")
    print("Hướng trang:", orient)

    with ProcessPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(process_image, [(p, orient[p.doc_id]) for p in pairs], chunksize=2))
    rows = [r for res in results for r in res]

    n_boundary: dict[str, int] = defaultdict(int)
    for r in rows:
        n_boundary[r["doc_id"]] += r["category"] == "boundary"
    ranked = sorted(n_boundary, key=lambda d: (-n_boundary[d], d))
    rng = np.random.default_rng(SEED)
    dev_docs = {grp[int(rng.integers(len(grp)))] for grp in (ranked[i : i + 3] for i in range(0, len(ranked), 3))}
    for r in rows:
        r["split"] = "dev" if r["doc_id"] in dev_docs else "eval"

    fields = ["line_id", "image_id", "doc_id", "split", "rotation", "x", "y", "w", "h", "category", "C",
              "shadow_frac", "a_lo", "a_hi", "penumbra_px", "angle_deg", "angle_coherence", "gt_sharpness",
              "ref_conf", "ref_text"]
    rows.sort(key=lambda r: r["line_id"])
    MANIFEST_FILE.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=MANIFEST_FILE.parent, suffix=".csv", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        with tmp_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        tmp_path.replace(MANIFEST_FILE)
    finally:
        tmp_path.unlink(missing_ok=True)

    print(f"Đã ghi {len(rows)} dòng vào {MANIFEST_FILE}")
    for split in ("dev", "eval"):
        sub = [r for r in rows if r["split"] == split]
        cnt = defaultdict(int)
        for r in sub:
            cnt[r["category"]] += 1
        print(f"  {split}: {len({r['doc_id'] for r in sub})} tài liệu, {len({r['image_id'] for r in sub})} ảnh, {dict(cnt)}")


if __name__ == "__main__":
    main()
