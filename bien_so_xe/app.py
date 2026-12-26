"""Trang thử: chọn ảnh xe, xem biển nào được nhận và đọc ra chữ gì.

Chạy: streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from nhan_bien import NhanBien, cat, ve

MODEL_BIEN = Path("ket_qua/tim_bien/weights/best.pt")
MODEL_DOC = Path("ket_qua/doc_bien/doc_bien.pt")
MODEL_NEN = Path("ket_qua/nen/weights/best.pt")
CANH_MAX = 1920
TEN_XE = {2: "Ô tô", 3: "Xe máy", 5: "Xe buýt", 7: "Xe tải"}


@st.cache_resource(show_spinner="Đang nạp mô hình...", max_entries=1)
def nap_may(model_bien: str, model_doc: str, model_nen: str, sua_luc: tuple[float, ...]) -> NhanBien:
    return NhanBien(model_bien, model_doc=model_doc, model_nen=model_nen)


def mo_anh(tep) -> np.ndarray:
    anh = ImageOps.exif_transpose(Image.open(tep)).convert("RGB")
    anh.thumbnail((CANH_MAX, CANH_MAX))
    return cv2.cvtColor(np.asarray(anh), cv2.COLOR_RGB2BGR)


def main() -> None:
    st.set_page_config(page_title="Nhận diện biển số xe", layout="wide")
    st.title("Nhận diện biển số xe")
    model_bien = st.sidebar.text_input("Mô hình tìm biển", str(MODEL_BIEN))
    model_doc = st.sidebar.text_input("Mô hình đọc chữ", str(MODEL_DOC))
    model_nen = st.sidebar.text_input("Mô hình nhìn nền", str(MODEL_NEN))
    tep_model = (model_bien, model_doc, model_nen)
    thieu = [m for m in tep_model if not Path(m).is_file()]
    if thieu:
        st.error(f"Chưa có {', '.join(thieu)}. Train hoặc chép mô hình vào rồi tải lại trang.")
        return

    tep = st.file_uploader("Ảnh có xe", type=["jpg", "jpeg", "png", "webp"])
    if tep is None:
        return
    try:
        anh = mo_anh(tep)
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        st.error("Không đọc được ảnh này.")
        return
    vat_the, bien = nap_may(*tep_model, tuple(Path(m).stat().st_mtime for m in tep_model))(anh)
    nhan = [b for b in bien if b["xe"]]

    trai, phai = st.columns([2, 1])
    trai.image(ve(anh, vat_the, bien), channels="BGR")
    if not nhan:
        phai.warning("Không có biển số nào gắn trên xe.")
    for b in nhan:
        phai.image(cat(anh, b["hop"]), channels="BGR", width=240)
        phai.subheader(b["chu"] or "Không đọc được")
        phai.caption(TEN_XE[b["xe"].lop] + ("" if b["chac"] else ", chưa chắc, nên xem lại bằng mắt"))
    loai = [{"lý do": b["ly_do"], "độ tin cậy": round(b["conf"], 2)} for b in bien if not b["xe"]]
    if loai:
        phai.write("Biển bị loại")
        phai.dataframe(pd.DataFrame(loai), hide_index=True)


if __name__ == "__main__":
    main()
