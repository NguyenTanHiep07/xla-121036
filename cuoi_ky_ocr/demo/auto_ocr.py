from __future__ import annotations

import csv
import os
import re
import shlex
import subprocess
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pytesseract
from langid.langid import LanguageIdentifier, model

from shadow_ocr import ocr

_VIE_CHARS = set(
    "ăâđêôơưĂÂĐÊÔƠƯ"
    "àảãáạằẳẵắặầẩẫấậèẻẽéẹềểễếệìỉĩíị"
    "òỏõóọồổỗốộờởỡớợùủũúụừửữứựỳỷỹýỵ"
    "ÀẢÃÁẠẰẲẴẮẶẦẨẪẤẬÈẺẼÉẸỀỂỄẾỆÌỈĨÍỊ"
    "ÒỎÕÓỌỒỔỖỐỘỜỞỠỚỢÙỦŨÚỤỪỬỮỨỰỲỶỸÝỴ"
)


@lru_cache(maxsize=1)
def _language_identifier() -> LanguageIdentifier:
    detector = LanguageIdentifier.from_modelstring(model, norm_probs=True)
    detector.set_languages(["vi", "en"])
    return detector


def _is_pure_english(text: str) -> bool:
    if any(ch in _VIE_CHARS for ch in text):
        return False
    en_lines = 0
    vi_lines = 0
    for line in text.splitlines():
        letters = [ch for ch in line if ch.isalpha()]
        if len(letters) < 4:
            continue
        lang, confidence = _language_identifier().classify(line)
        if lang == "vi" and confidence >= 0.75:
            vi_lines += 1
        elif lang == "en" and confidence >= 0.85:
            en_lines += 1
    return en_lines > 0 and vi_lines == 0


@dataclass(frozen=True)
class PageResult:
    text: str
    uncertain: bool


def _clean_line_words(items: list[tuple[float, str]]) -> tuple[str, list[float]]:
    filtered: list[tuple[float, str]] = []
    for conf, word in items:
        norm = ocr.normalize_text(word)
        if not norm:
            continue
        alnum = sum(ch.isalnum() for ch in norm)
        if conf < 22.0 and (alnum == 0 or len(norm) <= 2):
            continue
        if alnum == 0 and conf < 60.0:
            continue
        filtered.append((conf, norm))
    while filtered and sum(ch.isalnum() for ch in filtered[0][1]) == 0 and filtered[0][0] < 75.0:
        filtered.pop(0)
    while filtered and sum(ch.isalnum() for ch in filtered[-1][1]) == 0 and filtered[-1][0] < 75.0:
        filtered.pop()
    while len(filtered) >= 2 and len(filtered[-1][1]) == 1 and filtered[-1][0] < 45.0:
        filtered.pop()
    while len(filtered) >= 2 and len(filtered[0][1]) == 1 and filtered[0][0] < 45.0:
        filtered.pop(0)
    if not filtered:
        return "", []
    text = ocr.normalize_text(" ".join(w for _, w in filtered))
    confs = [c for c, _ in filtered]
    non_space = text.replace(" ", "")
    total_alnum = sum(ch.isalnum() for ch in non_space)
    if total_alnum == 0:
        return "", []
    alpha_ratio = total_alnum / max(len(non_space), 1)
    mean_conf = float(np.mean(confs))
    has_odd_sym = any(not ch.isalnum() and ch not in ".,;:!?\"'()-–—“”%" for ch in non_space)
    if len(filtered) >= 4 and alpha_ratio >= 0.75 and not has_odd_sym:
        if mean_conf < 25.0:
            return "", []
        return text, confs
    if mean_conf < 50.0:
        return "", []
    if has_odd_sym and len(non_space) <= 8 and mean_conf < 75.0:
        return "", []
    if (alpha_ratio < 0.65 or len(non_space) <= 3) and max(confs) < 78.0:
        return "", []
    return text, confs


def _parse_tsv_text(tsv_path: Path) -> tuple[str, list[float]]:
    lines_map: dict[tuple[int, int, int], list[tuple[float, str]]] = defaultdict(list)
    order: list[tuple[int, int, int]] = []
    with tsv_path.open(encoding="utf-8", newline="") as table:
        reader = csv.DictReader(table, delimiter="\t", quoting=csv.QUOTE_NONE)
        for row in reader:
            if row.get("level") != "5":
                continue
            txt = (row.get("text") or "").strip()
            if not txt:
                continue
            try:
                conf = float(row.get("conf", -1))
                key = (int(row["block_num"]), int(row["par_num"]), int(row["line_num"]))
            except (KeyError, ValueError):
                continue
            if conf < 0:
                continue
            if key not in lines_map:
                order.append(key)
            lines_map[key].append((conf, txt))

    paragraphs: list[str] = []
    cur_par: tuple[int, int] | None = None
    cur_lines: list[str] = []
    kept_scores: list[float] = []
    for key in order:
        line_text, confs = _clean_line_words(lines_map[key])
        if not line_text:
            continue
        par_key = (key[0], key[1])
        if cur_par is not None and par_key != cur_par and cur_lines:
            paragraphs.append("\n".join(cur_lines))
            cur_lines = []
        cur_par = par_key
        cur_lines.append(line_text)
        kept_scores.extend(confs)
    if cur_lines:
        paragraphs.append("\n".join(cur_lines))
    return "\n\n".join(paragraphs).strip(), kept_scores


def _recognize(image: Path, language: str, config: list[str], psm: int = 3) -> PageResult:
    output = image.with_suffix("")
    command = [
        pytesseract.pytesseract.tesseract_cmd,
        str(image),
        str(output),
        "-l",
        language,
        *config,
        "--oem",
        "1",
        "--psm",
        str(psm),
        "-c",
        "tessedit_create_tsv=1",
    ]
    proc = subprocess.run(command, capture_output=True, text=True)
    if proc.returncode:
        raise pytesseract.TesseractError(proc.returncode, proc.stderr.strip())
    text, scores = _parse_tsv_text(output.with_suffix(".tsv"))
    uncertain = bool(text) and (not scores or float(np.median(scores)) < 65.0)
    return PageResult(text, uncertain)


def _eng_config() -> list[str]:
    td = os.environ.get("TESSDATA_PREFIX", "")
    if td and (Path(td) / "eng.traineddata").is_file():
        return ["--tessdata-dir", td]
    return []


def read_upload_page(image: np.ndarray, vie_config: str, *, english_only: bool = False) -> PageResult:
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "page.png"
        if not cv2.imwrite(str(path), image):
            raise OSError("Không ghi được ảnh tạm để nhận dạng chữ.")
        if english_only:
            cfg = _eng_config()
            result = _recognize(path, "eng", cfg, 6)
            if not result.text and int(image.min()) < int(image.max()):
                result = _recognize(path, "eng", cfg, 11)
            return result

        vie_args = shlex.split(vie_config) if vie_config else []
        psm = 6
        result = _recognize(path, "vie", vie_args, psm)
        if not result.text and int(image.min()) < int(image.max()):
            psm = 11
            result = _recognize(path, "vie", vie_args, psm)
        if not result.text:
            return result
        if _is_pure_english(result.text):
            eng_res = _recognize(path, "eng", _eng_config(), psm)
            if eng_res.text:
                return eng_res
        return result
