from __future__ import annotations

import csv
import os
import shlex
import subprocess
import tempfile
import unicodedata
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
_VALID_SINGLE_WORDS = {"a", "A", "I", "ở", "Ở", "ý", "Ý", "à", "À", "ạ", "Ạ", "ô", "Ô", "ư", "Ư", "y", "Y"}
_ALLOWED_PUNCT = set(".,;:!?\"'()-–—“”%₫$€£¥&+=/°•*#[]@_≤≥×÷±")
_UPLOAD_ASCII_MAP = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "—": "-", "–": "-", "ﬁ": "fi", "ﬂ": "fl"})


def _normalize_upload_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).translate(_UPLOAD_ASCII_MAP).split())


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
    median_conf: float = 0.0
    short_paras: int = 0
    multi_column: bool = False
    fragmented: bool = False


def _is_droppable_edge_char(conf: float, token: str) -> bool:
    if len(token) != 1:
        return False
    if token.isdigit() or token in _VALID_SINGLE_WORDS:
        return conf < 18.0
    return conf < 38.0


def _clean_line_entries(
    items: list[tuple[float, str, tuple[int, int, int, int]]],
) -> tuple[str, list[float], tuple[int, int, int, int] | None]:
    filtered: list[tuple[float, str, tuple[int, int, int, int]]] = []
    for conf, word, box in items:
        norm = _normalize_upload_text(word)
        if not norm:
            continue
        alnum = sum(ch.isalnum() for ch in norm)
        if conf < 20.0 and (alnum == 0 or len(norm) <= 2):
            continue
        if alnum == 0 and conf < 60.0:
            continue
        filtered.append((conf, norm, box))
    while filtered and sum(ch.isalnum() for ch in filtered[0][1]) == 0 and filtered[0][0] < 75.0:
        filtered.pop(0)
    while filtered and sum(ch.isalnum() for ch in filtered[-1][1]) == 0 and filtered[-1][0] < 75.0:
        filtered.pop()
    while len(filtered) >= 2 and _is_droppable_edge_char(filtered[-1][0], filtered[-1][1]):
        filtered.pop()
    while len(filtered) >= 2 and _is_droppable_edge_char(filtered[0][0], filtered[0][1]):
        filtered.pop(0)
    if not filtered:
        return "", [], None
    text = _normalize_upload_text(" ".join(w for _, w, _ in filtered))
    confs = [c for c, _, _ in filtered]
    non_space = text.replace(" ", "")
    total_alnum = sum(ch.isalnum() for ch in non_space)
    if total_alnum == 0:
        return "", [], None
    alpha_ratio = total_alnum / max(len(non_space), 1)
    mean_conf = float(np.mean(confs))
    has_odd_sym = any(not ch.isalnum() and ch not in _ALLOWED_PUNCT for ch in non_space)
    merged_box = (
        min(b[0] for _, _, b in filtered),
        min(b[1] for _, _, b in filtered),
        max(b[2] for _, _, b in filtered),
        max(b[3] for _, _, b in filtered),
    )
    if len(filtered) >= 4 and alpha_ratio >= 0.75 and not has_odd_sym:
        if mean_conf < 25.0:
            return "", [], None
        return text, confs, merged_box
    if mean_conf < 35.0:
        return "", [], None
    if has_odd_sym and len(non_space) <= 8 and mean_conf < 72.0:
        return "", [], None
    if (alpha_ratio < 0.5 or len(non_space) <= 3) and max(confs) < 55.0:
        return "", [], None
    return text, confs, merged_box


def _clean_line_words(items: list[tuple[float, str]]) -> tuple[str, list[float]]:
    text, confs, _ = _clean_line_entries([(conf, word, (0, 0, 0, 0)) for conf, word in items])
    return text, confs


def _analyze_layout(block_boxes: dict[int, tuple[int, int, int, int]], line_heights: list[int]) -> tuple[bool, bool]:
    if len(block_boxes) < 2:
        return False, False
    med_lh = float(np.median(line_heights)) if line_heights else 20.0
    gutter_min = max(24.0, 1.2 * med_lh)
    col_y_min = max(4.0, 0.3 * med_lh)
    frag_y_min = max(3.0, 0.15 * med_lh)
    boxes = list(block_boxes.values())
    multi_column = False
    fragmented = False
    for i, (ax1, ay1, ax2, ay2) in enumerate(boxes):
        for bx1, by1, bx2, by2 in boxes[i + 1 :]:
            y_ov = min(ay2, by2) - max(ay1, by1)
            if y_ov <= frag_y_min:
                continue
            x_gap = max(ax1, bx1) - min(ax2, bx2)
            if x_gap > gutter_min:
                multi_column = multi_column or y_ov > col_y_min
            else:
                fragmented = True
    return multi_column, fragmented and not multi_column


def _parse_tsv_details(tsv_path: Path) -> tuple[str, list[float], int, bool, bool]:
    lines_map: dict[tuple[int, int, int], list[tuple[float, str, tuple[int, int, int, int]]]] = defaultdict(list)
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
                left = int(row.get("left", 0))
                top = int(row.get("top", 0))
                width = max(0, int(row.get("width", 0)))
                height = max(0, int(row.get("height", 0)))
            except (KeyError, ValueError):
                continue
            if conf < 0:
                continue
            if key not in lines_map:
                order.append(key)
            lines_map[key].append((conf, txt, (left, top, left + width, top + height)))

    paragraphs: list[str] = []
    cur_par: tuple[int, int] | None = None
    cur_lines: list[str] = []
    kept_scores: list[float] = []
    block_boxes: dict[int, tuple[int, int, int, int]] = {}
    line_heights: list[int] = []
    for key in order:
        line_text, confs, box = _clean_line_entries(lines_map[key])
        if not line_text:
            continue
        if box is not None and box[2] > box[0] and box[3] > box[1]:
            line_heights.append(box[3] - box[1])
            blk = key[0]
            if blk in block_boxes:
                bx1, by1, bx2, by2 = block_boxes[blk]
                block_boxes[blk] = (min(bx1, box[0]), min(by1, box[1]), max(bx2, box[2]), max(by2, box[3]))
            else:
                block_boxes[blk] = box
        par_key = (key[0], key[1])
        if cur_par is not None and par_key != cur_par and cur_lines:
            paragraphs.append("\n".join(cur_lines))
            cur_lines = []
        cur_par = par_key
        cur_lines.append(line_text)
        kept_scores.extend(confs)
    if cur_lines:
        paragraphs.append("\n".join(cur_lines))
    short_paras = sum(1 for p in paragraphs if "\n" not in p and len(p) <= 12)
    multi_column, fragmented = _analyze_layout(block_boxes, line_heights)
    return "\n\n".join(paragraphs).strip(), kept_scores, short_paras, multi_column, fragmented


def _parse_tsv_text(tsv_path: Path) -> tuple[str, list[float], int]:
    text, scores, short_paras, _, _ = _parse_tsv_details(tsv_path)
    return text, scores, short_paras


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
        "--dpi",
        "300",
        "-c",
        "tessedit_create_tsv=1",
    ]
    proc = subprocess.run(command, capture_output=True, text=True)
    if proc.returncode:
        raise pytesseract.TesseractError(proc.returncode, proc.stderr.strip())
    text, scores, short_paras, multi_column, fragmented = _parse_tsv_details(output.with_suffix(".tsv"))
    med = float(np.median(scores)) if scores else 0.0
    uncertain = bool(text) and (not scores or med < 65.0)
    return PageResult(text, uncertain, med, short_paras, multi_column, fragmented)


def _eng_config() -> list[str]:
    td = os.environ.get("TESSDATA_PREFIX", "")
    if td and (Path(td) / "eng.traineddata").is_file():
        return ["--tessdata-dir", td]
    return []


def _recognize_adaptive_psm(path: Path, language: str, config: list[str], non_flat: bool) -> tuple[PageResult, int]:
    res3 = _recognize(path, language, config, 3)
    if not res3.text:
        if non_flat:
            res6 = _recognize(path, language, config, 6)
            if res6.text:
                return res6, 6
            return _recognize(path, language, config, 11), 11
        return res3, 3
    if res3.multi_column:
        return res3, 3
    if res3.short_paras >= 2 or res3.uncertain or res3.fragmented:
        res6 = _recognize(path, language, config, 6)
        if res6.text and res6.short_paras < res3.short_paras and res6.median_conf >= res3.median_conf - 3.0:
            return res6, 6
        if res6.text and res3.fragmented and not res6.fragmented and res6.median_conf >= res3.median_conf - 2.0:
            return res6, 6
        if res6.text and res3.uncertain and res6.median_conf > res3.median_conf + 4.0:
            return res6, 6
    return res3, 3


def read_upload_page(image: np.ndarray, vie_config: str, *, english_only: bool = False) -> PageResult:
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "page.png"
        if not cv2.imwrite(str(path), image):
            raise OSError("Không ghi được ảnh tạm để nhận dạng chữ.")
        non_flat = int(image.min()) < int(image.max())
        if english_only:
            result, _ = _recognize_adaptive_psm(path, "eng", _eng_config(), non_flat)
            return result

        vie_args = shlex.split(vie_config) if vie_config else []
        result, chosen_psm = _recognize_adaptive_psm(path, "vie", vie_args, non_flat)
        if not result.text:
            return result
        if _is_pure_english(result.text):
            eng_res = _recognize(path, "eng", _eng_config(), chosen_psm)
            if eng_res.text:
                return eng_res
        return result
