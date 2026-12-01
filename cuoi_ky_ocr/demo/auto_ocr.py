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

_VIE_CHARS = set(
    "ăâđêôơưĂÂĐÊÔƠƯ"
    "àảãáạằẳẵắặầẩẫấậèẻẽéẹềểễếệìỉĩíị"
    "òỏõóọồổỗốộờởỡớợùủũúụừửữứựỳỷỹýỵ"
    "ÀẢÃÁẠẰẲẴẮẶẦẨẪẤẬÈẺẼÉẸỀỂỄẾỆÌỈĨÍỊ"
    "ÒỎÕÓỌỒỔỖỐỘỜỞỠỚỢÙỦŨÚỤỪỬỮỨỰỲỶỸÝỴ"
)
_VALID_SINGLE_WORDS = {"a", "A", "I", "ở", "Ở", "ý", "Ý", "à", "À", "ạ", "Ạ", "ô", "Ô", "ư", "Ư", "y", "Y"}
_STANDALONE_SINGLE_LINES = {"A", "I", "V", "X", "ở", "Ở", "ý", "Ý"}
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
    spans: tuple[tuple[float, float, str, float], ...] = ()


def _is_text_box(image: np.ndarray | None, box: tuple[int, int, int, int], conf: float) -> bool:
    if image is None or image.ndim != 2 or min(image.shape) < 60:
        return True
    ih, iw = image.shape
    x1, y1, x2, y2 = max(0, box[0]), max(0, box[1]), min(iw, box[2]), min(ih, box[3])
    if x2 - x1 < 2 or y2 - y1 < 3:
        return False
    box_p = image[y1:y2, x1:x2]
    otsu_t, _ = cv2.threshold(box_p, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    bg_pix = box_p[box_p > otsu_t]
    fg_pix = box_p[box_p <= otsu_t]
    if bg_pix.size == 0 or fg_pix.size == 0:
        return False
    bg_med = float(np.median(bg_pix))
    fg_med = float(np.median(fg_pix))
    contrast = bg_med - fg_med
    if contrast < 24.0:
        return False
    m = max(6, (y2 - y1) // 2)
    ctx = image[max(0, y1 - m) : min(ih, y2 + m), max(0, x1 - m) : min(iw, x2 + m)]
    ctx_paper = float((ctx >= 200).mean())
    ctx_mid = float(((ctx >= 70) & (ctx < 200)).mean())
    if bg_med >= 195.0 and ctx_paper >= 0.32 and ctx_mid <= 0.36:
        return True
    if fg_med <= 55.0 and bg_med >= 195.0 and contrast >= 120.0 and ctx_mid <= 0.28 and conf >= 78.0:
        return True
    return False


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
    words = text.split()
    junk = sum(1 for w in words if not any(ch.isalnum() for ch in w) or (len(w) == 1 and not w.isdigit() and w not in _VALID_SINGLE_WORDS))
    if len(words) >= 4 and junk >= 0.5 * len(words):
        return "", [], None
    if len(filtered) >= 4 and alpha_ratio >= 0.75 and not has_odd_sym:
        if mean_conf < 25.0:
            return "", [], None
        return text, confs, merged_box
    if mean_conf < 35.0:
        return "", [], None
    if len(non_space) == 1:
        ch = non_space[0]
        if ch in _VIE_CHARS and ch not in _VALID_SINGLE_WORDS:
            return "", [], None
        min_single_conf = 75.0 if (ch.isdigit() or ch in _STANDALONE_SINGLE_LINES) else 92.0
        if mean_conf < min_single_conf:
            return "", [], None
    if len(words) == 1 and len(non_space) <= 5:
        if (non_space.count("(") != non_space.count(")") or non_space.count("[") != non_space.count("]")) and mean_conf < 88.0:
            return "", [], None
        if non_space.startswith("(") and non_space.endswith(")") and mean_conf < 86.0:
            return "", [], None
    if has_odd_sym and len(non_space) <= 8 and mean_conf < 72.0:
        return "", [], None
    if len(non_space) <= 3 and max(confs) < 74.0:
        return "", [], None
    if alpha_ratio < 0.5 and max(confs) < 55.0:
        return "", [], None
    return text, confs, merged_box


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


def _parse_tsv_with_spans(
    tsv_path: Path, image: np.ndarray | None = None
) -> tuple[str, list[float], int, bool, bool, tuple[tuple[float, float, str, float], ...]]:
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
            wbox = (left, top, left + width, top + height)
            if not _is_text_box(image, wbox, conf):
                continue
            if key not in lines_map:
                order.append(key)
            lines_map[key].append((conf, txt, wbox))

    paragraphs: list[str] = []
    cur_par: tuple[int, int] | None = None
    cur_lines: list[str] = []
    kept_scores: list[float] = []
    block_boxes: dict[int, tuple[int, int, int, int]] = {}
    line_heights: list[int] = []
    spans: list[tuple[float, float, str, float]] = []
    inv_h = 1.0 / max(1, image.shape[0] if image is not None else 1000)
    for key in order:
        line_text, confs, box = _clean_line_entries(lines_map[key])
        if not line_text:
            continue
        if box is not None and box[2] > box[0] and box[3] > box[1]:
            line_heights.append(box[3] - box[1])
            spans.append((box[1] * inv_h, box[3] * inv_h, line_text, float(np.mean(confs))))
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
    return "\n\n".join(paragraphs).strip(), kept_scores, short_paras, multi_column, fragmented, tuple(spans)


def _parse_tsv_details(tsv_path: Path, image: np.ndarray | None = None) -> tuple[str, list[float], int, bool, bool]:
    text, scores, short_paras, multi_column, fragmented, _ = _parse_tsv_with_spans(tsv_path, image)
    return text, scores, short_paras, multi_column, fragmented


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
    page_img = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
    text, scores, short_paras, multi_column, fragmented, spans = _parse_tsv_with_spans(
        output.with_suffix(".tsv"), page_img
    )
    med = float(np.median(scores)) if scores else 0.0
    uncertain = bool(text) and (not scores or med < 65.0)
    return PageResult(text, uncertain, med, short_paras, multi_column, fragmented, spans)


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
    single_weak = " " not in res3.text and res3.median_conf < 80.0
    if res3.short_paras >= 2 or res3.uncertain or res3.fragmented or single_weak:
        res6 = _recognize(path, language, config, 6)
        if res6.text and res6.short_paras < res3.short_paras and res6.median_conf >= res3.median_conf - 3.0:
            return res6, 6
        if res6.text and res3.fragmented and not res6.fragmented and res6.median_conf >= res3.median_conf - 2.0:
            return res6, 6
        if res6.text and (res3.uncertain or single_weak) and not res6.fragmented and res6.short_paras <= res3.short_paras and res6.median_conf > res3.median_conf + 4.0:
            return res6, 6
    return res3, 3


def _read_single_scale(path: Path, vie_args: list[str], non_flat: bool, english_only: bool) -> PageResult:
    if english_only:
        return _recognize_adaptive_psm(path, "eng", _eng_config(), non_flat)[0]
    result, chosen_psm = _recognize_adaptive_psm(path, "vie", vie_args, non_flat)
    if result.text and _is_pure_english(result.text):
        eng_res = (
            _recognize_adaptive_psm(path, "eng", _eng_config(), non_flat)[0]
            if result.median_conf < 80.0
            else _recognize(path, "eng", _eng_config(), chosen_psm)
        )
        if eng_res.text and eng_res.median_conf >= result.median_conf - 5.0:
            return eng_res
        return result
    if non_flat and (not result.text or (result.uncertain and not any(ch in _VIE_CHARS for ch in result.text))):
        eng_res, _ = _recognize_adaptive_psm(path, "eng", _eng_config(), non_flat)
        if eng_res.text and (not result.text or eng_res.median_conf > result.median_conf + 6.0):
            return eng_res
    return result


def _merge_banner_results(full_res: PageResult, coarse_res: PageResult) -> PageResult:
    if not coarse_res.text or not coarse_res.spans:
        return full_res
    if not full_res.text or not full_res.spans:
        return coarse_res if coarse_res.median_conf >= 70.0 else full_res
    kept = list(full_res.spans)
    changed = False
    for cy1, cy2, ctxt, cconf in coarse_res.spans:
        if cconf < 72.0:
            continue
        overlaps: list[int] = []
        for idx, (fy1, fy2, _, _) in enumerate(kept):
            ov = min(fy2, cy2) - max(fy1, cy1)
            min_h = max(1e-4, min(fy2 - fy1, cy2 - cy1))
            if ov > 0.25 * min_h:
                overlaps.append(idx)
        if not overlaps:
            kept.append((cy1, cy2, ctxt, cconf))
            changed = True
        elif len(overlaps) == 1:
            fy1, fy2, ftxt, fconf = kept[overlaps[0]]
            longer_banner = (
                fy2 - fy1 >= 0.07
                and cconf >= 82.0
                and sum(c.isalnum() for c in ctxt) > sum(c.isalnum() for c in ftxt) + 1
            )
            if cconf > fconf + 6.0 or longer_banner:
                kept[overlaps[0]] = (cy1, cy2, ctxt, cconf)
                changed = True
    if not changed:
        return full_res
    kept.sort(key=lambda s: s[0])
    med = float(np.median([s[3] for s in kept]))
    return PageResult("\n\n".join(s[2] for s in kept), med < 65.0, med, 0, False, False, tuple(kept))


def read_upload_page(image: np.ndarray, vie_config: str, *, english_only: bool = False) -> PageResult:
    with tempfile.TemporaryDirectory() as folder:
        tmp_dir = Path(folder)
        path = tmp_dir / "page.png"
        if not cv2.imwrite(str(path), image):
            raise OSError("Không ghi được ảnh tạm để nhận dạng chữ.")
        non_flat = int(image.min()) < int(image.max())
        vie_args = shlex.split(vie_config) if vie_config else []
        full_res = _read_single_scale(path, vie_args, non_flat, english_only)
        if non_flat and max(image.shape) >= 1400 and len(full_res.spans) <= 3 and len(full_res.text) < 80:
            target_coarse = min(1200.0, max(880.0, 0.45 * max(image.shape)))
            sc = target_coarse / max(image.shape)
            h, w = image.shape[:2]
            coarse = cv2.resize(image, (max(1, round(w * sc)), max(1, round(h * sc))), interpolation=cv2.INTER_AREA)
            coarse_path = tmp_dir / "coarse.png"
            if cv2.imwrite(str(coarse_path), coarse):
                coarse_res = _read_single_scale(coarse_path, vie_args, non_flat, english_only)
                return _merge_banner_results(full_res, coarse_res)
        return full_res
