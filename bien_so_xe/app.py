"""Trang web gồm hai phần: thử nhận diện trên ảnh, và xem sổ xe vào ra của bãi.

Chạy: streamlit run app.py --server.address localhost
"""

from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from doc_bien import ten_mo
from nhan_bien import NhanBien, cat, ten_loai, ve
from trang_so import TEN_LOAI, trang_so

MODEL_BIEN = Path("ket_qua/tim_bien/weights/best.pt")
MODEL_DOC = Path("ket_qua/doc_bien/doc_bien.pt")
MODEL_NEN = Path("ket_qua/nen/weights/best.pt")
CANH_MAX = 1920


@st.cache_resource(show_spinner="Đang nạp mô hình...", max_entries=1)
def nap_may(model_bien: str, model_doc: str, model_nen: str, sua_luc: tuple[float, ...]) -> tuple[NhanBien, threading.Lock]:
    # Hai người mở trang cùng lúc thì dùng chung mô hình, phải đợi nhau.
    return NhanBien(model_bien, model_doc=model_doc, model_nen=model_nen), threading.Lock()


def mo_anh(tep) -> np.ndarray:
    anh = ImageOps.exif_transpose(Image.open(tep)).convert("RGB")
    anh.thumbnail((CANH_MAX, CANH_MAX))
    return cv2.cvtColor(np.asarray(anh), cv2.COLOR_RGB2BGR)


def mot_anh(tep, may: NhanBien, khoa: threading.Lock) -> list[dict]:
    try:
        anh = mo_anh(tep)
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        st.error(f"Không đọc được ảnh {tep.name}.")
        return []
    with khoa:
        vat_the, bien = may(anh)
    nhan = [b for b in bien if b["xe"]]

    trai, phai = st.columns([2, 1])
    trai.image(ve(anh, vat_the, bien), channels="BGR", caption=tep.name)
    if not nhan:
        phai.warning("Không có biển số nào gắn trên xe.")
    for b in nhan:
        phai.image(cat(anh, b["hop"]), channels="BGR", width=240)
        phai.subheader(b["chu"] or "Không đọc được")
        phai.caption(TEN_LOAI[ten_loai(b["xe"], b)] + ("" if b["chac"] else ", chưa chắc, nên xem lại bằng mắt"))
    loai = [{"lý do": b["ly_do"], "độ tin cậy": round(b["conf"], 2)} for b in bien if not b["xe"]]
    if loai:
        phai.write("Biển bị loại")
        phai.dataframe(pd.DataFrame(loai), hide_index=True)
    return [{"ảnh": tep.name, "biển số": b["chu"], "loại xe": TEN_LOAI[ten_loai(b["xe"], b)], "chắc": b["chac"]} for b in nhan]


def trang_anh() -> None:
    st.title("Nhận diện biển số xe")
    model_bien = st.sidebar.text_input("Mô hình tìm biển", str(MODEL_BIEN))
    model_doc = st.sidebar.text_input("Mô hình đọc chữ", str(MODEL_DOC))
    model_nen = st.sidebar.text_input("Mô hình nhìn nền", str(MODEL_NEN))
    tep_model = (model_bien, model_doc, model_nen)
    thieu = [m for m in tep_model if not Path(m).is_file()]
    if thieu:
        st.error(f"Chưa có {', '.join(thieu)}. Train hoặc chép mô hình vào rồi tải lại trang.")
        return

    cac_tep = st.file_uploader("Ảnh có xe, chọn được nhiều ảnh", type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True)
    if not cac_tep:
        return
    may, khoa = nap_may(*tep_model, tuple(p.stat().st_mtime for p in (*map(Path, tep_model), ten_mo(model_doc)) if p.is_file()))
    bang = [d for tep in cac_tep for d in mot_anh(tep, may, khoa)]
    if len(cac_tep) > 1 and bang:
        st.subheader("Tất cả các biển")
        st.dataframe(pd.DataFrame(bang), hide_index=True)


def main() -> None:
    st.set_page_config(page_title="Nhận diện biển số xe", layout="wide")
    st.navigation([st.Page(trang_anh, title="Thử trên ảnh"), st.Page(trang_so, title="Sổ xe vào ra")]).run()


if __name__ == "__main__":
    main()
