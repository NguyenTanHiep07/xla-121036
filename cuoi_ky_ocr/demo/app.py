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
from demo.pipeline import BG_WORK_SIDE, process_upload
from shadow_ocr.dataset import MANIFEST_FILE, decode_image_bytes, list_pairs, rotate
from shadow_ocr.methods import load_config
from shadow_ocr.metrics import cer_counts
from shadow_ocr.proposed import p_method

LOCKED = ROOT / "outputs" / "e2_params" / "locked_config.yaml"
LOCAL_TESSDATA = ROOT / "data" / "external" / "tessdata"
VIE_BEST_URL = "https://raw.githubusercontent.com/tesseract-ocr/tessdata_best/e12c65a915945e4c28e237a9b52bc4a8f39a0cec/vie.traineddata"
VIE_SHA256 = "b6b49293d95d0b6dbd8780174627e82c75be957b6f4ed9862155540d6b00bb45"
MIN_BEST_VIE_BYTES = 2_000_000
MAX_UPLOAD_SIDE = 2400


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
                "Trước khi nhận dạng, ảnh được tự động dựng thẳng hướng và khử nghiêng. Nếu dòng chữ bị cong "
                "do trang giấy uốn, đường tâm từng dòng được khớp bằng đa thức rồi nội suy thành trường dịch "
                "chuyển dọc cho cả trang để nắn thẳng mà vẫn giữ bố cục cột. "
                "Sau đó ảnh được đệm lề, phóng theo cỡ chữ thực tế và các vùng nhiễu ngoài văn bản được lọc bỏ. "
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
                gray, restored, ocr_img = process_upload(gray, params, system_langs)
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
