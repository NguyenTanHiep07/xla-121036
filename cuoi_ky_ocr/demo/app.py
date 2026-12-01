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


def _vn(val: float) -> str:
    return f"{val:g}".replace(".", ",")


def _lx(val: float) -> str:
    return f"{val:g}".replace(".", "{,}")


def show_calculation(
    params: dict, lines: pd.DataFrame, predicted: list[str], errors: list[int], total: int, percent: str, shape: tuple[int, ...]
) -> None:
    q = _vn(float(params["q"]))
    q_probe = _vn(float(params["q_probe"]))
    probe_sigma = _vn(float(params["probe_sigma"]))
    peak_guard = _vn(float(params["peak_guard"]))
    tau_low = _vn(float(params["tau_low"]))
    tau_high = _vn(float(params["tau_high"]))
    l_ref_lx = _lx(float(params["l_ref"]))
    w_large = int(params["w_large"])
    w_small = int(params["w_small"])
    probe_win = int(params["probe_window"])

    with st.expander("Cách tính", expanded=False):
        st.markdown("**Khử bóng**")
        if not LOCKED.is_file():
            st.caption("Đang dùng cấu hình mặc định vì chưa có cấu hình khóa từ E2.")
        if lines.empty:
            st.latex(r"\hat{B}_0=(1-w)L_1+wL_2")
        else:
            st.latex(r"\hat{B}=(1-w)L_1+wL_2")
        st.write(
            f"Nền lớn $L_1$ lấy phân vị {q}% trong cửa sổ {w_large} × {w_large}. "
            f"Nền nhỏ $L_2$ lấy giá trị thấp nhất của phân vị {q}% từ bốn nửa cửa sổ hướng kích thước {w_small}, "
            f"làm mượt Gauss ($\\sigma = 1{{,}}1$) và giữ sàn bằng {peak_guard} lần ước lượng tương ứng ở phân vị 98%. "
            f"Trọng số $w$ tăng tuyến tính theo độ lớn gradient Sobel của nền thăm dò "
            f"(phân vị {q_probe}% trong cửa sổ {probe_win} × {probe_win}, làm mượt $\\sigma = {probe_sigma}$) "
            f"qua khoảng {tau_low} đến {tau_high}, sau đó giãn cực đại cửa sổ {w_large} × {w_large} và làm mượt ($\\sigma = 2{{,}}5$)."
        )
        if lines.empty:
            st.latex(
                r"\begin{aligned}"
                r"\hat{B}_c &= \max\!\big(\hat{B}_0,\;0{,}96\,G_{1{,}5}(\phi_K(S))\big)"
                r"\\ \tilde{B} &= (1-w_p)\hat{B}_c+w_p\max(\hat{B}_c,B_p)"
                r"\\ \hat{B} &= \max(\tilde{B},\,B_{\min})"
                r"\end{aligned}"
            )
            st.write(
                "Trên ảnh tải lên, phép đóng hình thái $\\phi_K(S)$ (đường kính $K \\approx 5{,}5\\%$ cạnh dài, tối thiểu 55 px) "
                "tạo $\\hat{B}_c$ giữ nguyên ruột mực đen của chữ tiêu đề lớn thay vì nhầm là bóng đổ. "
                "Tại vùng ảnh chụp liên tục có độ lệch chuẩn bề mặt $s_1 > 12$ và tỷ lệ điểm phẳng theo $\\phi_K(S)$ dưới 42%, "
                "trọng số $w_p$ neo nền về $B_p = \\max(B_{\\min},\\,0{,}95\\,P_{92}(S),\\,205)$ kèm sàn "
                "$B_{\\min} = \\max(75,\\,0{,}38\\,P_{92}(S))$ để không tẩy trắng ảnh minh họa thành nét vẽ giả."
            )
        st.latex(
            r"\begin{aligned}u &="
            rf"\frac{{{l_ref_lx}\,S}}{{\max(\hat{{B}},1)}}"
            r"\\ I &= \operatorname{clip}(\operatorname{round}(u),0,255)\end{aligned}"
        )
        st.caption("$S$ là mức xám ban đầu, $\\hat{B}$ là nền giấy ước lượng và $I$ là mức xám sau khử bóng.")
        if lines.empty:
            st.markdown("**Tiền xử lý & nhận dạng trang tải lên**")
            scale_note = (
                f"Ảnh lớn hơn {MAX_UPLOAD_SIDE} px được thu về cạnh dài {MAX_UPLOAD_SIDE} px; "
                f"vì ảnh đang xử lý vượt {BG_WORK_SIDE} px nên nền $\\hat{{B}}$ được ước lượng ở cạnh dài {BG_WORK_SIDE} px rồi nội suy tuyến tính về kích thước ảnh. "
                if max(shape) > BG_WORK_SIDE
                else f"Ảnh vượt {MAX_UPLOAD_SIDE} px (nếu có) được thu về {MAX_UPLOAD_SIDE} px và ước lượng nền trực tiếp ở độ phân giải hiện tại ({shape[1]} × {shape[0]} px). "
            )
            st.write(
                scale_note
                + "Ảnh hiển thị ở mục *Sau khử bóng* đã được tự động xoay đúng chiều (0°/90°/180°/270° qua OSD) và khử nghiêng trang ($\\pm 18^\\circ$). "
                "Riêng bản ảnh đưa vào OCR được nắn thẳng dòng cong bằng trường dịch chuyển đa thức (khi độ uốn $\\ge 0{,}8$ chiều cao chữ), "
                "làm phẳng các khối ảnh chụp phi văn bản, đệm lề trắng 24 px và phóng thích nghi về cỡ chữ mục tiêu 30 px "
                "(kèm lượt đọc đa tỷ lệ 880–1200 px cho tiêu đề bìa cỡ lớn). "
                "Tesseract chạy mô hình `vie` (`tessdata_best`) trước, tự chuyển sang `eng` khi trang thuần tiếng Anh, "
                "chọn chế độ phân trang thích nghi (`--psm 3 / 6 / 11`) giữ thứ tự cột và kiểm định từng hộp từ theo độ tương phản Otsu cùng tỷ lệ giấy sáng xung quanh. "
                "Ảnh tải lên chưa có nhãn tham chiếu để tính CER."
            )
            return
        st.markdown("**Tỉ lệ lỗi ký tự (CER)**")
        st.write(
            "Từng hộp dòng biên bóng được đệm lặp biên 6 px, phóng 3× nội suy bậc ba rồi đọc bằng Tesseract (`--psm 7`, `eng`). "
            "Chuỗi dự đoán được so khoảng cách Levenshtein với nhãn từ ảnh sạch; mỗi phép chèn, xóa hoặc thay một ký tự tính một lỗi, "
            "mẫu số là tổng số ký tự nhãn kể cả khoảng trắng."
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
