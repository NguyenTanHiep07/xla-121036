from __future__ import annotations

import hashlib
import http.client
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytesseract
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from demo.auto_ocr import read_upload_page
from shadow_ocr.baselines import division_normalize
from shadow_ocr.dataset import MANIFEST_FILE, decode_image_bytes, list_pairs, rotate
from shadow_ocr.methods import load_config
from shadow_ocr.metrics import cer_counts
from shadow_ocr.proposed import estimate_background_p, p_method

LOCKED = ROOT / "outputs" / "e2_params" / "locked_config.yaml"
LOCAL_TESSDATA = ROOT / "data" / "external" / "tessdata"
VIE_BEST_URL = "https://raw.githubusercontent.com/tesseract-ocr/tessdata_best/e12c65a915945e4c28e237a9b52bc4a8f39a0cec/vie.traineddata"
VIE_SHA256 = "b6b49293d95d0b6dbd8780174627e82c75be957b6f4ed9862155540d6b00bb45"
MIN_BEST_VIE_BYTES = 2_000_000
MAX_UPLOAD_SIDE = 2400
BG_WORK_SIDE = 1400
OCR_TARGET_SIDE = 2410
OCR_MAX_SIDE = 3600
TARGET_GLYPH_PX = 30.0


def sample_lines() -> pd.DataFrame:
    rows = pd.read_csv(
        MANIFEST_FILE,
        dtype={"image_id": str, "ref_text": str},
        keep_default_na=False,
        na_values={k: [""] for k in ("penumbra_px", "angle_deg", "angle_coherence")},
    )
    required = {"image_id", "category", "rotation", "line_id", "x", "y", "w", "h", "ref_text"}
    if not required.issubset(rows.columns):
        raise ValueError("Manifest thiếu cột mô tả ảnh, vùng chữ hoặc nhãn.")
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
    if lines["rotation"].nunique() != 1 or lines["line_id"].duplicated().any():
        raise ValueError("Hướng ảnh hoặc mã dòng trong manifest không nhất quán.")
    angle = pd.to_numeric(lines["rotation"].iloc[0])
    if angle not in (0, 90, 180, 270):
        raise ValueError("Hướng ảnh trong manifest phải là 0°, 90°, 180° hoặc 270°.")
    gray = rotate(gray, int(angle))
    h, w = gray.shape
    boxes = lines[["x", "y", "w", "h"]].apply(pd.to_numeric)
    if not (np.isfinite(boxes).all().all() and boxes.eq(np.floor(boxes)).all().all()):
        raise ValueError("Tọa độ dòng trong manifest phải là số nguyên.")
    if (
        (boxes["x"] < 0)
        | (boxes["y"] < 0)
        | (boxes["w"] <= 0)
        | (boxes["h"] <= 0)
        | (boxes["x"] + boxes["w"] > w)
        | (boxes["y"] + boxes["h"] > h)
    ).any():
        raise ValueError("Vùng chữ trong manifest vượt kích thước ảnh đã xoay.")
    if not lines["ref_text"].str.len().sum():
        raise ValueError("Các dòng của ảnh mẫu thiếu văn bản tham chiếu.")
    return gray, lines


def read_upload() -> np.ndarray:
    photo = st.file_uploader("Chọn ảnh tài liệu", type=["jpg", "jpeg", "png", "webp"])
    if photo is None:
        st.stop()
    try:
        gray = decode_image_bytes(photo.getvalue())
    except ValueError as error:
        st.error(str(error))
        st.stop()
    if gray is None or gray.size == 0:
        st.error("Tệp này chưa đọc được. Hãy chọn một ảnh JPEG, PNG hoặc WebP khác.")
        st.stop()
    scale = min(1.0, MAX_UPLOAD_SIDE / max(gray.shape))
    if scale < 1.0:
        h, w = gray.shape
        gray = cv2.resize(gray, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    return gray


def _system_tessdata_dir() -> Path | None:
    td = os.environ.get("TESSDATA_PREFIX", "")
    if td and Path(td).is_dir():
        return Path(td)
    try:
        info = subprocess.check_output(
            [pytesseract.pytesseract.tesseract_cmd, "--list-langs"], stderr=subprocess.STDOUT, text=True
        )
        m = re.search(r'"([^"]+)"', info)
        if m and Path(m.group(1)).is_dir():
            return Path(m.group(1))
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def vietnamese_config(system_langs: set[str]) -> str:
    sys_dir = _system_tessdata_dir()
    if "vie" in system_langs and sys_dir is not None:
        sys_vie = sys_dir / "vie.traineddata"
        if sys_vie.is_file() and sys_vie.stat().st_size >= MIN_BEST_VIE_BYTES:
            return ""
    cached = LOCAL_TESSDATA / "vie.traineddata"
    config = f"--tessdata-dir {shlex.quote(str(LOCAL_TESSDATA))} "
    if cached.is_file():
        with cached.open("rb") as model:
            if hashlib.file_digest(model, "sha256").hexdigest() == VIE_SHA256:
                return config
    LOCAL_TESSDATA.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(dir=LOCAL_TESSDATA) as folder:
            path = Path(folder) / cached.name
            with urllib.request.urlopen(VIE_BEST_URL, timeout=15) as response, path.open("wb") as out:
                shutil.copyfileobj(response, out)
            with path.open("rb") as model:
                if hashlib.file_digest(model, "sha256").hexdigest() != VIE_SHA256:
                    raise OSError("Tệp mô hình tải về không đầy đủ.")
            path.replace(cached)
        return config
    except (OSError, http.client.HTTPException):
        if "vie" in system_langs:
            return ""
        raise


def restore_upload(gray: np.ndarray, params: dict) -> np.ndarray:
    scale = min(1.0, BG_WORK_SIDE / max(gray.shape))
    if scale >= 1.0:
        return p_method(gray, params)[0]
    h, w = gray.shape
    small = cv2.resize(gray, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    b_low, _ = estimate_background_p(small, params)
    b_high = cv2.resize(b_low, (w, h), interpolation=cv2.INTER_LINEAR)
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
    bh = cv2.morphologyEx(roi, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    otsu_t, _ = cv2.threshold(bh, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    thr = (bh > max(20.0, float(otsu_t))).astype(np.float32)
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


def deskew_page(restored: np.ndarray, fill: int = 235) -> np.ndarray:
    return apply_deskew(restored, estimate_skew_deg(restored), fill=fill)


def _median_glyph_height(straight: np.ndarray) -> float | None:
    h, w = straight.shape
    roi = straight[h // 6 : h - h // 6, w // 6 : w - w // 6]
    if roi.size < 400:
        roi = straight
    bh = cv2.morphologyEx(roi, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    otsu_t, _ = cv2.threshold(bh, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    ink = (bh > max(18.0, float(otsu_t))).astype(np.uint8)
    stats = cv2.connectedComponentsWithStats(ink)[2][1:]
    if not len(stats):
        return None
    hs = stats[:, cv2.CC_STAT_HEIGHT]
    ws = stats[:, cv2.CC_STAT_WIDTH]
    areas = stats[:, cv2.CC_STAT_AREA]
    valid = hs[(hs >= 5) & (hs <= 80) & (ws >= 2) & (ws <= 4 * hs) & (areas >= 10)]
    return float(np.median(valid)) if valid.size >= 12 else None


def prepare_upload_ocr(straight: np.ndarray, fill: int = 235) -> np.ndarray:
    padded = cv2.copyMakeBorder(straight, 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=fill)
    max_side = max(padded.shape)
    scale = max(1.0, OCR_TARGET_SIDE / max_side)
    glyph_h = _median_glyph_height(straight)
    if glyph_h is not None and glyph_h < TARGET_GLYPH_PX:
        scale = max(scale, TARGET_GLYPH_PX / glyph_h)
    scale = min(scale, 2.5, OCR_MAX_SIDE / max_side)
    return cv2.resize(padded, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) if scale > 1.02 else padded


def show_calculation(
    params: dict, lines: pd.DataFrame, predicted: list[str], errors: list[int], total: int, percent: str, shape: tuple[int, ...]
) -> None:
    with st.expander("Cách tính", expanded=False):
        st.markdown("**Khử bóng**")
        if not LOCKED.is_file():
            st.caption("Đang dùng cấu hình mặc định vì chưa có cấu hình khóa từ E2.")
        st.latex(r"\hat B=(1-w)L_1+wL_2")
        st.write(
            f"Nền lớn L₁ lấy phân vị {params['q']:g}% trong cửa sổ {params['w_large']} × {params['w_large']}. "
            f"Nền nhỏ L₂ lấy giá trị thấp nhất từ bốn nửa cửa sổ hướng ở kích thước {params['w_small']}, "
            f"rồi làm mượt và giữ sàn bằng {params['peak_guard']:g} lần ước lượng tương ứng ở phân vị 98%. "
            f"Trọng số w tăng về phía nền nhỏ khi độ lớn gradient của nền thăm dò tăng "
            f"qua khoảng {params['tau_low']:g} đến {params['tau_high']:g}, sau đó được lan rộng và làm mượt."
        )
        st.latex(
            r"\begin{aligned}u &="
            rf"\frac{{{params['l_ref']:g}\,S}}{{\max(\hat B,1)}}"
            r"\\ I &= \operatorname{clip}(\operatorname{round}(u),0,255)\end{aligned}"
        )
        st.caption("S là mức xám ban đầu, B̂ là nền giấy ước lượng và I là mức xám sau khử bóng.")
        if lines.empty:
            if max(shape) > BG_WORK_SIDE:
                st.write(f"Nền được ước lượng ở cạnh dài {BG_WORK_SIDE} px rồi nội suy tuyến tính về kích thước ảnh đang xử lý.")
            st.write(
                "Trước khi nhận dạng toàn trang, ảnh được tự động dựng thẳng hướng, khử nghiêng dòng chữ, "
                "đệm lề trắng và phóng theo cỡ chữ thực tế rồi lọc bỏ các vùng nhiễu ngoài văn bản. "
                "Ảnh tải lên chưa có văn bản tham chiếu để tính CER."
            )
            return
        st.markdown("**Tỉ lệ lỗi ký tự (CER)**")
        st.write(
            "Từng dòng được so với nhãn OCR từ ảnh sạch. Mỗi lần chèn, xóa hoặc thay một ký tự "
            "tính một lỗi. Mẫu số là tổng số ký tự nhãn, kể cả khoảng trắng."
        )
        latex_percent = percent.replace(",", "{,}")
        st.latex(rf"\mathrm{{CER}}=\frac{{{sum(errors)}}}{{{total}}}\times100\%={latex_percent}\%")
        st.dataframe(
            pd.DataFrame(
                {
                    "Dòng": lines["line_id"].tolist(),
                    "Nhãn từ ảnh sạch": lines["ref_text"].tolist(),
                    "OCR": predicted,
                    "Số lỗi": errors,
                }
            ),
            hide_index=True,
        )


def main() -> None:
    st.set_page_config(page_title="Đọc chữ dưới bóng đổ", layout="centered")
    st.html(Path(__file__).with_name("style.css"))
    st.title("Đọc chữ dưới bóng đổ")
    st.caption("Khử bóng và tự động đọc chữ in tiếng Việt, tiếng Anh trên ảnh tài liệu.")
    source = st.radio("Nguồn ảnh", ["Ảnh mẫu", "Tải ảnh lên"], horizontal=True, label_visibility="collapsed")
    lines = pd.DataFrame()
    uncertain = False
    lang = "eng"
    if source == "Ảnh mẫu":
        try:
            gray, lines = read_sample()
        except FileNotFoundError:
            st.info("Để dùng ảnh mẫu, chạy python scripts/download_osr.py và kiểm tra manifest. Bạn cũng có thể chọn Tải ảnh lên.")
            st.stop()
        except ValueError as error:
            st.error(f"Dữ liệu mẫu chưa hợp lệ. {error}")
            st.stop()
    else:
        lang = "vie"
        gray = read_upload()

    params = load_config(LOCKED if LOCKED.is_file() else ROOT / "configs" / "default.yaml")["P"]
    predicted: list[str] = []
    errors: list[int] = []
    total = 0
    with st.spinner("Đang đọc chữ…"):
        try:
            from shadow_ocr import ocr

            if lines.empty:
                system_langs = set(pytesseract.get_languages())
                if "eng" not in system_langs:
                    st.error("Cần cài eng.traineddata cho Tesseract để đọc tiếng Anh và tiếng Việt.")
                    st.stop()
                english_only = False
                try:
                    extra_cfg = vietnamese_config(system_langs)
                except (OSError, http.client.HTTPException):
                    st.warning(
                        "Chưa nạp được mô hình tiếng Việt. Kiểm tra kết nối rồi thử lại, "
                        "hoặc cài vie.traineddata cho Tesseract."
                    )
                    st.button("Thử lại")
                    if not st.button("Đọc riêng tiếng Anh"):
                        st.stop()
                    english_only = True
                    extra_cfg = ""
                restored = restore_upload(gray, params)
                gray, restored = auto_upright(gray, restored, system_langs)
                fill_val = int(round(float(params["l_ref"])))
                skew_deg = estimate_skew_deg(restored)
                restored = apply_deskew(restored, skew_deg, fill=fill_val)
                ocr_img = prepare_upload_ocr(restored, fill=fill_val)
                result = read_upload_page(ocr_img, extra_cfg, english_only=english_only)
                content, uncertain = result.text, result.uncertain
            else:
                restored = p_method(gray, params)[0]
                boxes = lines[["x", "y", "w", "h"]].to_numpy(dtype=int)
                predicted = ocr.read_lines([restored[y:y + h, x:x + w] for x, y, w, h in boxes])
                content = "\n".join(predicted)
                errors, total = cer_counts(predicted, lines["ref_text"].tolist())
        except (OSError, RuntimeError, pytesseract.TesseractError, pytesseract.TesseractNotFoundError) as error:
            st.error(f"Tesseract chưa đọc được ảnh. Kiểm tra ngôn ngữ {lang} và đường dẫn TESSERACT_CMD. {error}")
            st.stop()

    original, processed = st.columns(2)
    original.image(gray, caption="Ảnh đầu vào", width="stretch")
    processed.image(restored, caption="Sau khử bóng", width="stretch")

    st.subheader("Văn bản nhận dạng")
    percent = f"{100 * sum(errors) / total:.2f}".replace(".", ",") if total else ""
    if total:
        st.caption(f"{len(lines)} dòng có biên bóng · Tỉ lệ lỗi ký tự {percent}%")
    if uncertain:
        st.warning("OCR chưa chắc chắn về một số từ trong ảnh này. Hãy đối chiếu với ảnh gốc.")
    if content.strip():
        st.code(content, language=None, wrap_lines=True)
    else:
        st.info("Không tìm thấy chữ. Hãy thử ảnh rõ nét hơn.")
    show_calculation(params, lines, predicted, errors, total, percent, gray.shape)


if __name__ == "__main__":
    main()
