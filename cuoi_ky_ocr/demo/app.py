from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytesseract
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shadow_ocr.baselines import division_normalize
from shadow_ocr.dataset import MANIFEST_FILE, decode_image_bytes, list_pairs, rotate
from shadow_ocr.methods import load_config
from shadow_ocr.metrics import corpus_cer
from shadow_ocr.proposed import estimate_background_p, p_method

LOCKED = ROOT / "outputs" / "e2_params" / "locked_config.yaml"
MAX_UPLOAD_SIDE = 2400
BG_WORK_SIDE = 1000
OCR_TARGET_SIDE = 3200

st.set_page_config(page_title="Đọc chữ dưới bóng đổ", layout="centered")
st.html(Path(__file__).with_name("style.css"))


def sample_lines() -> pd.DataFrame:
    rows = pd.read_csv(
        MANIFEST_FILE,
        dtype={"image_id": str, "ref_text": str},
        keep_default_na=False,
        na_values={k: [""] for k in ("penumbra_px", "angle_deg", "angle_coherence")},
    )
    return rows.loc[rows["category"] == "boundary"]


def read_sample() -> tuple[np.ndarray, pd.DataFrame]:
    rows = sample_lines()
    ids = sorted(rows["image_id"].unique())
    if not ids:
        st.error("Danh sách ảnh mẫu chưa có dòng chữ. Bạn có thể chọn Tải ảnh lên.")
        st.stop()
    default = ids.index("011_011") if "011_011" in ids else 0
    image_id = st.selectbox("Chọn ảnh mẫu", ids, index=default, format_func=lambda i: f"OSR · {i}")
    lines = rows.loc[rows["image_id"] == image_id]
    pair = next((p for p in list_pairs() if p.image_id == image_id), None)
    gray = cv2.imread(str(pair.shadow), cv2.IMREAD_GRAYSCALE) if pair else None
    if gray is None:
        raise FileNotFoundError(image_id)
    return rotate(gray, int(lines["rotation"].iloc[0])), lines


def read_upload() -> np.ndarray:
    upload = st.file_uploader("Chọn ảnh tài liệu", type=["jpg", "jpeg", "png"])
    if upload is None:
        st.stop()
    gray = decode_image_bytes(upload.getvalue())
    if gray is None or gray.size == 0:
        st.error("Tệp này chưa đọc được. Hãy chọn một ảnh JPEG hoặc PNG khác.")
        st.stop()
    scale = min(1.0, MAX_UPLOAD_SIDE / max(gray.shape))
    if scale < 1.0:
        h, w = gray.shape
        gray = cv2.resize(gray, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    return gray


def restore_upload(gray: np.ndarray, params: dict) -> np.ndarray:
    scale = min(1.0, BG_WORK_SIDE / max(gray.shape))
    if scale >= 1.0:
        return p_method(gray, params)[0]
    h, w = gray.shape
    small = cv2.resize(gray, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    b_low, _ = estimate_background_p(small, params)
    b_high = cv2.resize(b_low, (w, h), interpolation=cv2.INTER_CUBIC)
    return division_normalize(gray, b_high, float(params["l_ref"]))


def prepare_upload_ocr(restored: np.ndarray) -> np.ndarray:
    scale = min(2.5, max(1.0, OCR_TARGET_SIDE / max(restored.shape)))
    up = cv2.resize(restored, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) if scale > 1.0 else restored
    blur = cv2.GaussianBlur(up, (0, 0), 1.2)
    return np.clip(np.round(1.6 * up.astype(np.float64) - 0.6 * blur.astype(np.float64)), 0, 255).astype(np.uint8)


st.title("Đọc chữ dưới bóng đổ")
st.caption("Khử bóng và nhận dạng chữ in tiếng Việt, tiếng Anh trên ảnh tài liệu.")
source = st.radio("Nguồn ảnh", ["Ảnh mẫu", "Tải ảnh lên"], horizontal=True, label_visibility="collapsed")
lines = pd.DataFrame()
upload_lang = "eng"
if source == "Ảnh mẫu":
    try:
        gray, lines = read_sample()
    except FileNotFoundError:
        st.info("Để dùng ảnh mẫu, chạy python scripts/download_osr.py và kiểm tra manifest. Bạn cũng có thể chọn Tải ảnh lên.")
        st.stop()
else:
    try:
        from shadow_ocr import ocr as _ocr_setup

        langs = set(pytesseract.get_languages())
    except Exception:
        langs = {"eng"}
    if "vie" in langs:
        choice = st.radio("Ngôn ngữ tài liệu", ["Tiếng Việt", "Tiếng Anh"], horizontal=True, label_visibility="collapsed")
        upload_lang = "vie" if choice == "Tiếng Việt" else "eng"
    else:
        st.caption("Chưa cài gói ngôn ngữ vie cho Tesseract; đang đọc bằng tiếng Anh.")
    gray = read_upload()

params = load_config(LOCKED if LOCKED.is_file() else ROOT / "configs" / "default.yaml")["P"]
cer = None
with st.spinner("Đang đọc chữ…"):
    try:
        from shadow_ocr import ocr
    except RuntimeError as error:
        st.error(str(error))
        st.stop()
    restored = p_method(gray, params)[0] if not lines.empty else restore_upload(gray, params)
    try:
        if lines.empty:
            raw_text = pytesseract.image_to_string(prepare_upload_ocr(restored), lang=upload_lang, config="--oem 1 --psm 3")
            content = "\n".join(ocr.normalize_text(ln) for ln in raw_text.splitlines()).strip()
        else:
            boxes = lines[["x", "y", "w", "h"]].to_numpy(dtype=int)
            predicted = ocr.read_lines([restored[y:y + h, x:x + w] for x, y, w, h in boxes])
            content = "\n".join(predicted).strip()
            cer = corpus_cer(predicted, lines["ref_text"].tolist())
    except (pytesseract.TesseractError, pytesseract.TesseractNotFoundError) as error:
        st.error(f"Tesseract chưa đọc được ảnh. Kiểm tra bộ ngôn ngữ {upload_lang} và đường dẫn TESSERACT_CMD. {error}")
        st.stop()

original, processed = st.columns(2)
original.image(gray, caption="Ảnh gốc", width="stretch")
processed.image(restored, caption="Sau khử bóng", width="stretch")

st.subheader("Văn bản nhận dạng")
if cer is not None:
    st.caption(f"{len(lines)} dòng có biên bóng · Tỉ lệ lỗi ký tự so với nhãn mẫu {cer:.1%}".replace(".", ","))
if content:
    st.code(content, language=None, wrap_lines=True)
else:
    st.info("Không tìm thấy chữ. Hãy thử ảnh rõ nét hơn.")
