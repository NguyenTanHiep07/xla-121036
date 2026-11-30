from __future__ import annotations

import os
import shutil
import sys
import unicodedata
from pathlib import Path

import cv2
import numpy as np
import pytesseract

OCR_SCALE = 3.0
OCR_MAX_SIDE = 32767
OCR_MAX_PIXELS = 64_000_000
OCR_CONFIG = "--oem 1 --psm 7"

_ASCII_MAP = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "—": "-", "–": "-", "|": "I", "ﬁ": "fi", "ﬂ": "fl"})


def _setup_tesseract() -> None:
    cands = [os.environ.get("TESSERACT_CMD"), shutil.which("tesseract"), str(Path(sys.executable).parent / "tesseract")]
    for c in cands:
        if c and Path(c).is_file():
            pytesseract.pytesseract.tesseract_cmd = c
            if not os.environ.get("TESSDATA_PREFIX"):
                for td in (
                    Path(c).parent.parent / "share" / "tessdata",
                    Path(c).resolve().parent.parent / "share" / "tessdata",
                    Path("/usr/share/tesseract-ocr/5/tessdata"),
                    Path("/usr/share/tesseract-ocr/4.00/tessdata"),
                ):
                    if (td / "eng.traineddata").is_file():
                        os.environ["TESSDATA_PREFIX"] = str(td)
                        break
            os.environ.setdefault("OMP_THREAD_LIMIT", "1")
            return
    raise RuntimeError("Không tìm thấy tesseract. Cài Tesseract 5 hoặc đặt biến môi trường TESSERACT_CMD.")


_setup_tesseract()


def tesseract_version() -> str:
    return str(pytesseract.get_tesseract_version())


def normalize_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).translate(_ASCII_MAP)
    return " ".join(s.split())


def prepare_line(crop: np.ndarray) -> np.ndarray:
    if crop.ndim != 2 or not crop.size:
        raise ValueError("Ảnh dòng chữ phải là mảng xám 2D khác rỗng.")
    if crop.dtype != np.uint8:
        crop = np.clip(np.round(np.nan_to_num(crop.astype(np.float64), nan=0.0, posinf=255.0, neginf=0.0)), 0, 255).astype(np.uint8)
    pad = cv2.copyMakeBorder(crop, 6, 6, 6, 6, cv2.BORDER_REPLICATE)
    h, w = pad.shape
    max_side = max(h, w)
    if max_side * OCR_SCALE <= OCR_MAX_SIDE and (h * OCR_SCALE) * (w * OCR_SCALE) <= OCR_MAX_PIXELS:
        return cv2.resize(pad, None, fx=OCR_SCALE, fy=OCR_SCALE, interpolation=cv2.INTER_CUBIC)
    scale = min(OCR_SCALE, OCR_MAX_SIDE / max_side, float(np.sqrt(OCR_MAX_PIXELS / (h * w))))
    new_w = max(1, min(OCR_MAX_SIDE, int(w * scale)))
    new_h = max(1, min(OCR_MAX_SIDE, int(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    return cv2.resize(pad, (new_w, new_h), interpolation=interp)


def read_line(crop: np.ndarray) -> str:
    return normalize_text(pytesseract.image_to_string(prepare_line(crop), lang="eng", config=OCR_CONFIG))


def read_lines(crops: list[np.ndarray]) -> list[str]:
    import tempfile

    if len(crops) < 2:
        return [read_line(crop) for crop in crops]
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for i, crop in enumerate(crops):
            path = Path(tmp) / f"{i}.pgm"
            if not cv2.imwrite(str(path), prepare_line(crop)):
                raise OSError(f"Không ghi được ảnh OCR {path}")
            paths.append(str(path))
        pages = Path(tmp) / "pages.txt"
        pages.write_text("\n".join(paths) + "\n", encoding="utf-8")
        output = pytesseract.image_to_string(str(pages), lang="eng", config=OCR_CONFIG)
        results = output.split("\f")
        if len(results) == len(crops):
            return [normalize_text(line) for line in results]
        return [read_line(crop) for crop in crops]
