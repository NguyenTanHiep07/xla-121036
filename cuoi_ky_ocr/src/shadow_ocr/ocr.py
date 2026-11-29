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
OCR_CONFIG = "--oem 1 --psm 7"

_ASCII_MAP = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "—": "-", "–": "-", "|": "I", "ﬁ": "fi", "ﬂ": "fl"})


def _setup_tesseract() -> None:
    cands = [os.environ.get("TESSERACT_CMD"), shutil.which("tesseract"), str(Path(sys.executable).parent / "tesseract")]
    for c in cands:
        if c and Path(c).exists():
            pytesseract.pytesseract.tesseract_cmd = c
            if "TESSDATA_PREFIX" not in os.environ:
                for td in (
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
    pad = cv2.copyMakeBorder(crop, 6, 6, 6, 6, cv2.BORDER_REPLICATE)
    return cv2.resize(pad, None, fx=OCR_SCALE, fy=OCR_SCALE, interpolation=cv2.INTER_CUBIC)


def read_line(crop: np.ndarray) -> str:
    return normalize_text(pytesseract.image_to_string(prepare_line(crop), lang="eng", config=OCR_CONFIG))


def read_lines(crops: list[np.ndarray]) -> list[str]:
    """Run one OCR process on a list of single-line images, preserving empty pages."""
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
        # Some engine builds suppress separators for empty pages.
        return [read_line(crop) for crop in crops]
