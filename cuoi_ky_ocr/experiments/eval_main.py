from __future__ import annotations

import hashlib
import os
import re
import subprocess
from importlib.metadata import version
import sys
import tempfile
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parents[1])]

import cv2
import pandas as pd
import pytesseract

from experiments.common import LOCKED_CONFIG, OUT, load_locked_config, load_manifest, run_methods
from shadow_ocr.dataset import MANIFEST_FILE, OSR_ROOT, PROJECT_ROOT, list_pairs
from shadow_ocr.methods import ABLATION, ALTERNATIVES, BASELINES
from shadow_ocr.ocr import tesseract_version

EVAL_RECORDS = OUT / "eval_records.csv"


def _find_eng_traineddata() -> Path:
    candidates: list[Path] = []
    tessdata = os.environ.get("TESSDATA_PREFIX")
    if tessdata:
        candidates.extend([Path(tessdata) / "eng.traineddata", Path(tessdata) / "tessdata" / "eng.traineddata"])
    for cand in candidates:
        if cand.is_file():
            return cand
    info = subprocess.check_output(
        [pytesseract.pytesseract.tesseract_cmd, "--list-langs"], stderr=subprocess.STDOUT, text=True
    )
    location = re.search(r'List of available languages in "([^"]+)"', info)
    if location:
        cand = Path(location.group(1)) / "eng.traineddata"
        if cand.is_file():
            return cand
    raise FileNotFoundError("Không tìm thấy eng.traineddata. Kiểm tra TESSDATA_PREFIX.")


def input_signature() -> str:
    if not LOCKED_CONFIG.is_file():
        load_locked_config()
    digest = hashlib.sha256()
    files = [MANIFEST_FILE, LOCKED_CONFIG, Path(__file__).with_name("common.py")]
    files.extend(sorted((PROJECT_ROOT / "src" / "shadow_ocr").glob("*.py")))
    for path in files:
        digest.update(path.read_bytes())
    for package in ("numpy", "scipy", "scikit-image", "pytesseract"):
        digest.update(version(package).encode())
    digest.update(cv2.__version__.encode())
    digest.update(tesseract_version().encode())
    digest.update(_find_eng_traineddata().read_bytes())
    return digest.hexdigest()


def dataset_signature(image_ids: set[str]) -> str | None:
    # Published records can still be read without a local OSR installation.
    if not OSR_ROOT.exists() or not any(OSR_ROOT.glob("Control_Original0*/*.jpg")):
        return None
    pairs = {pair.image_id: pair for pair in list_pairs()}
    digest = hashlib.sha256()
    for image_id in sorted(image_ids):
        if image_id not in pairs:
            raise FileNotFoundError(f"Thiếu ảnh OSR {image_id}. Chạy python scripts/download_osr.py.")
        pair = pairs[image_id]
        for path in (pair.shadow, pair.gt, pair.mask):
            digest.update(path.name.encode())
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def get_eval_records(force: bool = False) -> pd.DataFrame:
    signature = input_signature()
    names = BASELINES + ABLATION + ALTERNATIVES
    lines = load_manifest("eval")
    osr_signature = dataset_signature(set(lines["image_id"]))
    if EVAL_RECORDS.exists() and not force:
        # Preserve empty OCR outputs and literal text such as "NA".
        try:
            df = pd.read_csv(EVAL_RECORDS, dtype={"doc_id": str, "image_id": str},
                             keep_default_na=False, na_values={key: [""] for key in
                                 ("dark_bias", "penumbra_run", "penumbra_px", "angle_deg", "angle_coherence")},
                             converters={"pred": str, "ref_text": str})
        except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError):
            df = pd.DataFrame()
        required = set(lines.columns) | {"method", "pred", "dist", "n_ref", "exact", "dark_bias",
                                         "page_ms", "C_run", "penumbra_run", "input_sha256"}
        same_photos = osr_signature is None or ("osr_sha256" in df and df["osr_sha256"].eq(osr_signature).all())
        if same_photos and required.issubset(df.columns) and df["input_sha256"].eq(signature).all():
            expected = pd.MultiIndex.from_product([names, lines["line_id"]])
            actual = pd.MultiIndex.from_frame(df[["method", "line_id"]])
            if actual.is_unique and len(actual) == len(expected) and expected.difference(actual).empty:
                return df
    cfg = load_locked_config()
    df = run_methods(lines, [(n, n, cfg) for n in names])
    df["input_sha256"] = signature
    df["osr_sha256"] = osr_signature
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=OUT, suffix=".csv", delete=False) as tmp:
        path = Path(tmp.name)
    try:
        df.to_csv(path, index=False)
        path.replace(EVAL_RECORDS)
    finally:
        path.unlink(missing_ok=True)
    return df


if __name__ == "__main__":
    d = get_eval_records(force=True)
    print(d.groupby("method")["exact"].mean())
