"""Chuyển sổ SQLite thành dữ liệu cho giao diện cục bộ."""
from datetime import date

from doc_bien import cho_excel, chuan_hoa
from so_xe import COT_LUOT, HUONG, con_trong_bai, ghep_luot

TEN_LOAI = {
    "o to": "Ô tô", "xe may": "Xe máy", "xe buyt": "Xe buýt", "xe tai": "Xe tải",
    "xe may dien": "Xe máy điện", "xe dap": "Xe đạp, xe đạp điện", "": "",
}
TEN_COT = dict(bien="Biển số", loai="Loại xe", vao="Giờ vào", ra="Giờ ra",
               phut="Số phút gửi", ghi_chu="Ghi chú")


def anh_cua(so, dong, cot):
    if not dong[cot]:
        return None
    tep = (so.thu_muc / dong[cot]).resolve()
    if tep.is_relative_to(so.thu_muc.resolve() / "anh") and tep.suffix == ".jpg" and tep.is_file():
        return tep


def chi_tiet(so, ma):
    b = so.bang()
    d = b[b.ma == ma]
    if d.empty:
        raise ValueError("Lượt này không còn trong sổ. Hãy tải lại.")
    return d.iloc[0]


def doc_so(so, nhom, tim, trang, csv=False):
    b = so.bang()
    luot = ghep_luot(b)
    trong = con_trong_bai(luot)
    cho = b[~b.chac]
    nay = b[b.luc.str[:10] == date.today().isoformat()]
    dem = dict(trong=len(trong), cho=len(cho), tatca=len(luot),
               vao=int((nay.huong == "vao").sum()), ra=int((nay.huong == "ra").sum()))
    ds = {"trong": trong, "cho": cho, "tatca": luot}.get(nhom)
    if ds is None or (csv and nhom == "cho"):
        raise ValueError("Nhóm lượt không hợp lệ.")
    ds = ds[ds.bien.str.contains(chuan_hoa(tim), regex=False)].iloc[::-1]
    if csv:
        out = ds[COT_LUOT[:6]].assign(bien=ds.bien.map(cho_excel), loai=ds.loai.map(TEN_LOAI))
        return out.rename(columns=TEN_COT).to_csv(index=False).encode("utf-8-sig")
    trang = max(1, min(trang, (len(ds)+19)//20))
    dong = ds.iloc[20*(trang-1):20*trang]
    if nhom == "cho":
        dong = dong[["ma", "bien", "loai", "huong", "luc", "ly_do"]]
    return dict(dem=dem, tong=len(ds), trang=trang, dong=dong.to_dict("records"))


def ghi_so(so, d):
    if not isinstance(d, dict) or not isinstance(d.get("bien", ""), str):
        raise ValueError("Dữ liệu không hợp lệ.")
    lenh, bien = d.get("lenh"), chuan_hoa(d.get("bien", ""))
    if lenh != "bo" and not 1 <= len(bien) <= 24:
        raise ValueError("Hãy nhập biển số hoặc số vé từ 1 đến 24 ký tự.")
    if lenh == "them":
        if d.get("huong") not in HUONG or d.get("loai") not in TEN_LOAI or not d["loai"]:
            raise ValueError("Chọn hướng và loại xe.")
        so.them(d["huong"], bien, True, d["loai"], sua_tay=True)
    elif lenh in ("sua", "bo"):
        ma = int(d["ma"])
        chi_tiet(so, ma)
        if lenh == "sua":
            so.sua(ma, bien)
        else:
            so.bo(ma)
    else:
        raise ValueError("Thao tác không hợp lệ.")
    return {"ok": True}
