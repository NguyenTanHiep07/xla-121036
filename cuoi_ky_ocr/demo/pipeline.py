from __future__ import annotations

import cv2
import numpy as np
import pytesseract
from scipy.spatial import KDTree

from shadow_ocr.baselines import division_normalize
from shadow_ocr.dataset import rotate
from shadow_ocr.proposed import estimate_background_p

BG_WORK_SIDE = 1400
OCR_TARGET_SIDE = 2410
OCR_MAX_SIDE = 3600
TARGET_GLYPH_PX = 30.0
MIN_LINES = 3
MIN_LINE_WIDTH = 8.0
MAX_FIT_RMS = 0.3
MIN_SHIFT = 0.8
MIN_GLYPHS = 20
MAX_LINE_THICKNESS = 2.0


def restore_upload(gray: np.ndarray, params: dict) -> np.ndarray:
    scale = min(1.0, BG_WORK_SIDE / max(gray.shape))
    h, w = gray.shape
    small = (
        cv2.resize(gray, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else gray
    )
    b_fine, _ = estimate_background_p(small, params)
    if min(small.shape) >= 80:
        p_lit = float(np.percentile(small, 92))
        k_close = max(55, int(round(0.055 * max(small.shape))) | 1)
        se_big = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close))
        c_big = cv2.morphologyEx(small, cv2.MORPH_CLOSE, se_big).astype(np.float64)
        b_stroke = np.maximum(b_fine, 0.96 * cv2.GaussianBlur(c_big, (0, 0), 1.5))
        k1 = max(9, int(round(0.012 * max(small.shape))) | 1)
        c1 = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k1, k1))).astype(np.float32)
        m1 = cv2.blur(c1, (61, 61))
        s1 = np.sqrt(np.maximum(cv2.blur(c1 * c1, (61, 61)) - m1 * m1, 0.0))
        flat_to_cbig = cv2.blur(((c_big - small.astype(np.float64)) <= 14.0).astype(np.float32), (61, 61))
        tex_raw = ((s1 > 12.0) & (flat_to_cbig < 0.42)).astype(np.float32)
        tex_eroded = cv2.erode(tex_raw, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
        photo_w = cv2.GaussianBlur(tex_eroded, (0, 0), 25.0).astype(np.float64)
        b_floor = max(75.0, 0.38 * p_lit) if p_lit > 0 else 1.0
        b_photo = max(b_floor, 0.95 * p_lit, 205.0)
        b_comb = np.maximum((1.0 - photo_w) * b_stroke + photo_w * np.maximum(b_stroke, b_photo), b_floor)
    else:
        b_comb = b_fine
    b_high = cv2.resize(b_comb, (w, h), interpolation=cv2.INTER_LINEAR) if scale < 1.0 else b_comb
    return division_normalize(gray, b_high, float(params["l_ref"]))


def auto_upright(gray: np.ndarray, restored: np.ndarray, system_langs: set[str]) -> tuple[np.ndarray, np.ndarray]:
    if "osd" not in system_langs or min(restored.shape) < 120:
        return gray, restored
    try:
        osd = pytesseract.image_to_osd(restored, output_type=pytesseract.Output.DICT)
        deg = int(osd.get("rotate", 0))
        conf = float(osd.get("orientation_conf", 0.0))
        if deg in (90, 180, 270) and conf >= 3.0:
            return rotate(gray, deg), rotate(restored, deg)
    except (pytesseract.TesseractError, ValueError, TypeError):
        pass
    return gray, restored


def estimate_skew_deg(restored: np.ndarray, max_deg: float = 18.0) -> float:
    if min(restored.shape) < 120:
        return 0.0
    scale = min(1.0, 900 / max(restored.shape))
    sm = (
        cv2.resize(
            restored,
            (max(1, round(restored.shape[1] * scale)), max(1, round(restored.shape[0] * scale))),
            interpolation=cv2.INTER_AREA,
        )
        if scale < 1.0
        else restored
    )
    h, w = sm.shape
    roi = sm[h // 10 : h - h // 10, w // 10 : w - w // 10]
    if roi.size == 0:
        return 0.0
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    bh = cv2.morphologyEx(roi, cv2.MORPH_BLACKHAT, se)
    local_bg = cv2.dilate(roi, se)
    otsu_t, _ = cv2.threshold(bh, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    thr = ((bh > max(20.0, float(otsu_t))) & (local_bg >= 195)).astype(np.float32)
    if float(thr.sum()) < 80.0:
        return 0.0
    rh, rw = thr.shape
    center = (rw / 2.0, rh / 2.0)

    def profile_energy(ang: float) -> float:
        mat = cv2.getRotationMatrix2D(center, ang, 1.0)
        rot = cv2.warpAffine(thr, mat, (rw, rh), flags=cv2.INTER_LINEAR, borderValue=0)
        proj = rot.sum(axis=1)
        return float(np.sum(np.diff(proj) ** 2))

    base = profile_energy(0.0)
    coarse = np.arange(-max_deg, max_deg + 0.01, 1.0)
    best = float(coarse[int(np.argmax([profile_energy(float(a)) for a in coarse]))])
    fine = np.arange(max(-max_deg, best - 1.0), min(max_deg, best + 1.0) + 0.01, 0.2)
    best = float(fine[int(np.argmax([profile_energy(float(a)) for a in fine]))])
    if abs(best) < 0.6 or profile_energy(best) < 1.12 * max(base, 1e-6):
        return 0.0
    return best


def apply_deskew(restored: np.ndarray, angle: float, fill: int = 235) -> np.ndarray:
    if abs(angle) < 0.6:
        return restored
    h, w = restored.shape
    rad = np.deg2rad(abs(angle))
    new_w = max(w, int(round(w * np.cos(rad) + h * np.sin(rad))))
    new_h = max(h, int(round(h * np.cos(rad) + w * np.sin(rad))))
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    mat[0, 2] += (new_w - w) / 2.0
    mat[1, 2] += (new_h - h) / 2.0
    return cv2.warpAffine(
        restored, mat, (new_w, new_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=fill
    )


def _median_glyph_height(straight: np.ndarray) -> float | None:
    h, w = straight.shape
    roi = straight[h // 12 : h - h // 12, w // 12 : w - w // 12]
    if roi.size < 400:
        roi = straight
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    bh = cv2.morphologyEx(roi, cv2.MORPH_BLACKHAT, se)
    local_bg = cv2.dilate(roi, se)
    otsu_t, _ = cv2.threshold(bh, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    ink = ((bh > max(18.0, float(otsu_t))) & (local_bg >= 195)).astype(np.uint8)
    _, _, stats_all, centers_all = cv2.connectedComponentsWithStats(ink)
    stats = stats_all[1:]
    centers = centers_all[1:]
    if not len(stats):
        return None
    hs = stats[:, cv2.CC_STAT_HEIGHT]
    ws = stats[:, cv2.CC_STAT_WIDTH]
    areas = stats[:, cv2.CC_STAT_AREA]
    mask = (hs >= 5) & (hs <= 80) & (ws >= 2) & (ws <= 4 * hs) & (areas >= 10)
    valid = hs[mask]
    if valid.size < 12:
        return None
    if valid.size >= MIN_GLYPHS and not _horizontal_text(np.asarray(centers)[mask]):
        return None
    return float(np.median(valid))


def prepare_upload_ocr(straight: np.ndarray, fill: int = 235) -> np.ndarray:
    padded = cv2.copyMakeBorder(straight, 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=fill)
    max_side = max(padded.shape)
    scale = max(1.0, OCR_TARGET_SIDE / max_side)
    glyph_h = _median_glyph_height(straight)
    if glyph_h is not None and glyph_h < TARGET_GLYPH_PX:
        scale = max(scale, TARGET_GLYPH_PX / glyph_h)
    scale = min(scale, 2.5, OCR_MAX_SIDE / max_side)
    return cv2.resize(padded, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) if scale > 1.02 else padded


def _suppress_photo_blocks(straight: np.ndarray, fill: int = 235) -> np.ndarray:
    if min(straight.shape) < 120:
        return straight
    h, w = straight.shape
    sc = min(1.0, 900.0 / max(h, w))
    sm = (
        cv2.resize(straight, (max(1, round(w * sc)), max(1, round(h * sc))), interpolation=cv2.INTER_AREA)
        if sc < 1.0
        else straight
    )
    sh, sw = sm.shape
    k_dil = max(25, int(round(0.04 * max(sh, sw))) | 1)
    local_paper = cv2.dilate(sm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_dil, k_dil)))
    k1 = max(7, int(round(0.012 * max(sh, sw))) | 1)
    c1 = cv2.morphologyEx(sm, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k1, k1))).astype(np.float32)
    m1 = cv2.blur(c1, (45, 45))
    s1 = np.sqrt(np.maximum(cv2.blur(c1 * c1, (45, 45)) - m1 * m1, 0.0))
    paper_frac = cv2.blur((sm >= 205).astype(np.float32), (45, 45))
    non_paper = ((local_paper < 200) | ((paper_frac < 0.28) & (s1 > 11.0))).astype(np.uint8) * 255
    non_paper = cv2.morphologyEx(
        non_paper,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
        borderType=cv2.BORDER_REPLICATE,
    )
    contours, _ = cv2.findContours(non_paper, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = max(1200, int(0.03 * sh * sw))
    mask_sm = np.zeros((sh, sw), dtype=np.uint8)
    for cnt in contours:
        if cv2.contourArea(cnt) >= min_area:
            cv2.drawContours(mask_sm, [cnt], -1, 255, thickness=cv2.FILLED)
    if not mask_sm.any():
        return straight
    kd = k_dil // 2 | 1
    mask_sm = cv2.dilate(mask_sm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kd, kd)))
    paper_keep = ((local_paper >= 228) & (paper_frac >= 0.45)).astype(np.uint8)
    n_pk, lab_pk, st_pk, _ = cv2.connectedComponentsWithStats(paper_keep)
    min_paper_island = max(900, int(0.02 * sh * sw))
    for i in range(1, n_pk):
        if st_pk[i, cv2.CC_STAT_AREA] >= min_paper_island:
            mask_sm[lab_pk == i] = 0
    if float((mask_sm > 0).mean()) >= 0.80:
        b = max(4, min(sh, sw) // 25)
        mask_sm[:b, :] = 255
        mask_sm[-b:, :] = 255
        mask_sm[:, :b] = 255
        mask_sm[:, -b:] = 255
    alpha = cv2.GaussianBlur(mask_sm.astype(np.float32) / 255.0, (0, 0), 3.0)
    if sc < 1.0:
        alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.round((1.0 - alpha) * straight.astype(np.float32) + alpha * float(fill)).astype(np.uint8)


def upload_ocr_input(straight: np.ndarray, fill: int = 235, *, dewarp: bool = True) -> np.ndarray:
    flat = dewarp_page(straight, _median_glyph_height(straight), fill=fill) if dewarp else None
    cleaned = _suppress_photo_blocks(straight if flat is None else flat, fill=fill)
    return prepare_upload_ocr(cleaned, fill=fill)


def process_upload(
    gray: np.ndarray, params: dict, system_langs: set[str], *, dewarp: bool = True
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    restored = restore_upload(gray, params)
    gray, restored = auto_upright(gray, restored, system_langs)
    fill = int(round(float(params["l_ref"])))
    restored = apply_deskew(restored, estimate_skew_deg(restored), fill=fill)
    return gray, restored, upload_ocr_input(restored, fill=fill, dewarp=dewarp)


def _ink_mask(img: np.ndarray, glyph_h: float) -> np.ndarray:
    k = max(15, int(2.5 * glyph_h)) | 1
    bh = cv2.morphologyEx(img, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    t, _ = cv2.threshold(bh, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return (bh > max(18.0, float(t))).astype(np.uint8)


def _horizontal_text(centers: np.ndarray) -> bool:
    if len(centers) < MIN_GLYPHS:
        return False
    _, idx = KDTree(centers).query(centers, k=2)
    nearest = np.asarray(idx, dtype=np.intp)[:, 1]
    step = np.abs(centers[nearest] - centers)
    return float(np.mean(step[:, 0] > step[:, 1])) > 0.5


def _text_lines(img: np.ndarray, glyph_h: float) -> list[tuple[np.ndarray, np.ndarray]]:
    n, lab, st, centers = cv2.connectedComponentsWithStats(_ink_mask(img, glyph_h))
    hs, ws, area = st[:, cv2.CC_STAT_HEIGHT], st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_AREA]
    keep = (hs >= 0.3 * glyph_h) & (hs <= 2.2 * glyph_h) & (ws <= 6 * glyph_h) & (area >= 8)
    keep[0] = False
    glyphs = keep[np.asarray(lab, dtype=np.intp)].astype(np.uint8)
    letters = keep & (hs >= 0.5 * glyph_h) & (ws <= 2 * glyph_h)
    if not _horizontal_text(np.asarray(centers)[letters]):
        return []
    smear = cv2.morphologyEx(glyphs, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (int(2.2 * glyph_h) | 1, 1)))
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(smear)
    step = max(4, int(glyph_h))
    lines = []
    for i in range(1, n2):
        width = int(st2[i, cv2.CC_STAT_WIDTH])
        if width < MIN_LINE_WIDTH * glyph_h or st2[i, cv2.CC_STAT_AREA] > MAX_LINE_THICKNESS * glyph_h * width:
            continue
        ys, xs = np.nonzero((lab2 == i) & (glyphs > 0))
        cx, cy = [], []
        for b0 in range(int(xs.min()), int(xs.max()) + 1, step):
            m = (xs >= b0) & (xs < b0 + step)
            if m.sum() >= 3:
                cx.append(float(xs[m].mean()))
                cy.append((float(ys[m].min()) + float(ys[m].max())) / 2.0)
        if len(cx) >= 4:
            lines.append((np.array(cx), np.array(cy)))
    return lines


def _line_offsets(cx: np.ndarray, cy: np.ndarray, glyph_h: float) -> tuple[int, int, float, np.ndarray] | None:
    deg = 3 if len(cx) >= 10 else 1
    coef = np.polyfit(cx, cy, deg)
    if float(np.sqrt(np.mean((cy - np.polyval(coef, cx)) ** 2))) > MAX_FIT_RMS * glyph_h:
        return None
    pad = int(glyph_h)
    x0, x1 = int(cx.min()) - pad, int(cx.max()) + pad
    xs = np.arange(x0, x1 + 1)
    center = np.polyval(coef, np.clip(xs, cx.min(), cx.max()))
    ref = float(np.median(center))
    return x0, x1, ref, center - ref


def dewarp_page(img: np.ndarray, glyph_h: float | None, fill: int = 235) -> np.ndarray | None:
    if img.ndim != 2 or img.dtype != np.uint8 or glyph_h is None or not np.isfinite(glyph_h) or glyph_h <= 0:
        return None
    h, w = img.shape
    fits = [f for cx, cy in _text_lines(img, glyph_h) if (f := _line_offsets(cx, cy, glyph_h)) is not None]
    if len(fits) < MIN_LINES or max(float(np.abs(d).max()) for *_, d in fits) < MIN_SHIFT * glyph_h:
        return None
    fits.sort(key=lambda f: f[2])
    step = max(2, int(glyph_h) // 2)
    cols = np.arange(0, w, step)
    grid = np.full((h, len(cols)), np.nan)
    rows = np.arange(h, dtype=np.float64)
    for j, x in enumerate(cols):
        ys = [ref for x0, x1, ref, _ in fits if x0 <= x <= x1]
        ds = [d[x - x0] for x0, x1, _, d in fits if x0 <= x <= x1]
        if ys:
            grid[:, j] = np.interp(rows, ys, ds)
    have = ~np.isnan(grid[0])
    if not have.any():
        return None
    idx = np.where(have, np.arange(len(cols)), 0)
    np.maximum.accumulate(idx, out=idx)
    first = int(np.argmax(have))
    idx[:first] = first
    grid = grid[:, idx]
    shift = cv2.resize(cv2.GaussianBlur(grid, (0, 0), sigmaX=1.0, sigmaY=glyph_h / 2), (w, h), interpolation=cv2.INTER_LINEAR)
    mapx = np.tile(np.arange(w, dtype=np.float32), (h, 1))
    mapy = (rows[:, None] + shift).astype(np.float32)
    return cv2.remap(img, mapx, mapy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=fill)
