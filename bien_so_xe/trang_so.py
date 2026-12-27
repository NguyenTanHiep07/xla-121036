"""Trang xem sổ xe vào ra: xe đang trong bãi, các lượt cần xem lại, tìm lượt cũ. Mở từ app.py."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from doc_bien import cho_excel, chuan_hoa, dung_dang
from so_xe import COT_LUOT, THU_MUC, SoXe, con_trong_bai, ghep_luot

TEN_LOAI = {
    "o to": "Ô tô", "xe may": "Xe máy", "xe buyt": "Xe buýt", "xe tai": "Xe tải",
    "xe may dien": "Xe máy điện", "xe dap": "Xe đạp, xe đạp điện", "": "",
}
TEN_HUONG = {"vao": "Vào", "ra": "Ra"}
TEN_COT = {"bien": "biển số", "loai": "loại xe", "vao": "giờ vào", "ra": "giờ ra", "phut": "số phút gửi", "ghi_chu": "ghi chú"}
SO_XEM_LAI = 10


def dep(luot: pd.DataFrame) -> pd.DataFrame:
    return luot[COT_LUOT[:6]].assign(loai=luot["loai"].map(TEN_LOAI), phut=luot["phut"].astype("string").fillna("")).rename(columns=TEN_COT)


def anh_cua(so: SoXe, d, cot: str = "anh") -> str | None:
    tep = so.thu_muc / getattr(d, cot)
    return str(tep) if getattr(d, cot) and tep.is_file() else None


def o_sua(so: SoXe, d, cho: str) -> None:
    """Ô sửa biển số của một dòng trong sổ."""
    with st.form(f"{cho}_{d.ma}"):
        st.write(f"{TEN_HUONG[d.huong]} lúc {d.luc}, {TEN_LOAI.get(d.loai, d.loai)}")
        if d.ly_do and not d.chac:
            st.caption(f"Lý do: {d.ly_do}")
        chu = chuan_hoa(st.text_input("Biển số hoặc số vé", d.bien))
        luu, bo = st.columns(2)
        if luu.form_submit_button("Lưu", type="primary"):
            if not chu:
                st.error("Chưa gõ biển số.")
            else:
                so.sua(d.ma, chu)
                st.rerun()
        if bo.form_submit_button("Bỏ dòng này"):
            so.bo(d.ma)
            st.rerun()


def xem_lai(so: SoXe, b: pd.DataFrame) -> None:
    can = b[~b["chac"]].iloc[::-1]
    st.subheader(f"Cần xem lại ({len(can)})")
    st.caption("Camera đọc chưa chắc hoặc xe không có biển. Xe đạp, xe điện không biển thì gõ số vé vào ô biển số, lúc vào và lúc ra gõ giống nhau.")
    for d in can.head(SO_XEM_LAI).itertuples():
        trai, giua, phai = st.columns([2, 1, 2])
        if anh_cua(so, d):
            trai.image(anh_cua(so, d))
        if anh_cua(so, d, "anh_bien"):
            giua.image(anh_cua(so, d, "anh_bien"))
        with phai:
            o_sua(so, d, "xem_lai")
    if len(can) > SO_XEM_LAI:
        st.caption(f"Còn {len(can) - SO_XEM_LAI} dòng cũ hơn, sẽ hiện dần khi xử lý xong các dòng trên.")


def ghi_tay(so: SoXe) -> None:
    with st.sidebar.form("ghi_tay", clear_on_submit=True):
        st.write("Ghi tay khi camera bỏ sót")
        chu = chuan_hoa(st.text_input("Biển số hoặc số vé"))
        loai = st.selectbox("Loại xe", [k for k in TEN_LOAI if k], format_func=TEN_LOAI.get, index=1)
        huong = st.radio("Hướng", [*TEN_HUONG], format_func=TEN_HUONG.get, horizontal=True)
        if st.form_submit_button("Ghi"):
            if not chu:
                st.error("Chưa gõ biển số.")
                return
            so.them(huong, chu, True, loai, sua_tay=True)
            st.success(f"Đã ghi {chu}." + ("" if dung_dang(chu) else " Không giống dạng biển số Việt Nam, sẽ coi là số vé."))


def trang_so() -> None:
    st.title("Sổ xe vào ra")
    thu_muc = Path(st.sidebar.text_input("Thư mục sổ", str(THU_MUC)))
    if not (thu_muc / "so_xe.db").is_file():
        st.info("Chưa có sổ. Chạy nhan_bien_video.py với camera cổng thì sổ sẽ tự tạo.")
        return
    so = SoXe(thu_muc)
    ghi_tay(so)
    st.sidebar.button("Tải lại")

    b = so.bang()
    luot = ghep_luot(b)
    trong = con_trong_bai(luot)
    hom_nay = b[b["luc"].str[:10] == pd.Timestamp.now().strftime("%Y-%m-%d")]
    cot = st.columns(4)
    cot[0].metric("Xe trong bãi", len(trong))
    cot[1].metric("Vào hôm nay", int((hom_nay["huong"] == "vao").sum()))
    cot[2].metric("Ra hôm nay", int((hom_nay["huong"] == "ra").sum()))
    cot[3].metric("Cần xem lại", int((~b["chac"]).sum()))

    trong_bai, can_xem, tat_ca = st.tabs(["Xe trong bãi", "Cần xem lại", "Tất cả các lượt"])
    with trong_bai:
        st.dataframe(dep(trong.iloc[::-1])[["biển số", "loại xe", "giờ vào"]], hide_index=True)
    with can_xem:
        xem_lai(so, b)
    with tat_ca:
        tim = chuan_hoa(st.text_input("Tìm biển số, gõ vài ký tự cũng được"))
        loc = luot[luot["bien"].str.contains(tim, regex=False)] if tim else luot
        chon = st.dataframe(dep(loc.iloc[::-1]), hide_index=True, on_select="rerun", selection_mode="single-row")
        st.download_button("Tải bảng này (CSV)", dep(loc.assign(bien=loc["bien"].map(cho_excel))).to_csv(index=False).encode("utf-8-sig"), "luot_xe.csv", "text/csv")
        if chon.selection.rows:
            d = loc.iloc[::-1].iloc[chon.selection.rows[0]]
            for cot_anh, ma, ten in zip(st.columns(2), (d["ma_vao"], d["ma_ra"]), ("Lúc vào", "Lúc ra")):
                for dong in b[b["ma"] == ma].itertuples():
                    if anh_cua(so, dong):
                        cot_anh.image(anh_cua(so, dong), caption=ten)
                    with cot_anh:
                        o_sua(so, dong, "tra_cuu")
