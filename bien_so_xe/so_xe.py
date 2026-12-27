"""Sổ xe vào ra của bãi: mỗi lần xe qua cổng là một dòng kèm ảnh, rồi ghép lượt vào với lượt ra.

nhan_bien_video.py --huong vao/ra tự ghi vào đây. Xem và sửa trên trang app.py, hoặc:
    python so_xe.py                      # xe đang trong bãi
    python so_xe.py --xuat luot_xe.csv   # xuất tất cả các lượt để mở bằng Excel
"""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from doc_bien import cho_excel, chuan_hoa, khoang_cach
from du_lieu import ghi_anh

THU_MUC = Path("ket_qua/so_xe")
HUONG = ("vao", "ra")
CANH_ANH = 1280  # ảnh lưu lại chỉ để người xem, không cần to
COT_LUOT = ["bien", "loai", "vao", "ra", "phut", "ghi_chu", "ma_vao", "ma_ra"]

TAO_BANG = """
CREATE TABLE IF NOT EXISTS qua_cong (
    ma INTEGER PRIMARY KEY,
    luc TEXT NOT NULL,
    huong TEXT NOT NULL,
    bien TEXT NOT NULL,
    chac INTEGER NOT NULL,
    loai TEXT NOT NULL,
    anh TEXT NOT NULL DEFAULT '',
    anh_bien TEXT NOT NULL DEFAULT '',
    sua_tay INTEGER NOT NULL DEFAULT 0,
    bo INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS theo_bien ON qua_cong (bien, luc);
CREATE TABLE IF NOT EXISTS nhat_ky (
    id INTEGER PRIMARY KEY, ma INTEGER NOT NULL, luc TEXT DEFAULT CURRENT_TIMESTAMP,
    cu TEXT, moi TEXT, chac_cu INTEGER, chac_moi INTEGER, bo INTEGER, sua_tay INTEGER
);
CREATE TRIGGER IF NOT EXISTS sua_luot AFTER UPDATE OF bien, chac, bo, sua_tay ON qua_cong
WHEN OLD.bien != NEW.bien OR OLD.chac != NEW.chac OR OLD.bo != NEW.bo OR OLD.sua_tay != NEW.sua_tay
BEGIN
    INSERT INTO nhat_ky(ma, cu, moi, chac_cu, chac_moi, bo, sua_tay)
    VALUES (NEW.ma, OLD.bien, NEW.bien, OLD.chac, NEW.chac, NEW.bo, NEW.sua_tay);
END;
CREATE TABLE IF NOT EXISTS doi_chieu (
    ma INTEGER PRIMARY KEY, mau TEXT, vao INTEGER, lech REAL, ly_do TEXT
);
"""


def viet_gio(luc: datetime) -> str:
    return luc.isoformat(sep=" ", timespec="seconds")


class SoXe:
    """Cổng vào, cổng ra và trang xem là ba chương trình riêng cùng mở một tệp, nên mỗi lần dùng mới mở rồi đóng ngay."""

    def __init__(self, thu_muc: Path = THU_MUC):
        self.thu_muc = Path(thu_muc)
        self.thu_muc.mkdir(mode=0o700, parents=True, exist_ok=True)
        with closing(self._mo()) as db, db:
            db.executescript(TAO_BANG)

    def _mo(self) -> sqlite3.Connection:
        return sqlite3.connect(self.thu_muc / "so_xe.db", timeout=15)

    def _chay(self, lenh: str, gia_tri=()) -> int:
        with closing(self._mo()) as db, db:
            return db.execute(lenh, gia_tri).lastrowid

    def them(self, huong: str, bien: str, chac: bool, loai: str = "", luc: datetime | None = None, sua_tay: bool = False) -> int:
        if huong not in HUONG:
            raise ValueError(f"Hướng phải là vao hoặc ra, không phải {huong!r}")
        return self._chay(
            "INSERT INTO qua_cong (luc, huong, bien, chac, loai, sua_tay) VALUES (?, ?, ?, ?, ?, ?)",
            (viet_gio(luc or datetime.now()), huong, chuan_hoa(bien), int(chac), loai, int(sua_tay)),
        )

    def ghi_cong(self, huong, bien, chac, loai, mau, luc):
        """So khớp và ghi trong cùng giao dịch. Màu chỉ có thể hạ độ tin cậy."""
        if huong not in HUONG:
            raise ValueError(huong)
        bien = chuan_hoa(bien)
        vao = lech = None
        ly_do = ""
        with closing(self._mo()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if bien:
                truoc = db.execute(
                    "SELECT q.ma,q.huong,q.loai,q.chac,d.mau FROM qua_cong q LEFT JOIN doi_chieu d ON q.ma=d.ma "
                    "WHERE q.bo=0 AND q.bien=? AND q.luc<=? ORDER BY q.luc DESC,q.ma DESC LIMIT 1",
                    (bien, viet_gio(luc))).fetchone()
                if huong == "vao":
                    if truoc and (truoc[1] == "vao" or not truoc[3]):
                        ly_do = "lượt trước chưa kết thúc rõ ràng"
                elif not truoc or truoc[1] != "vao":
                    ly_do = "thiếu lượt vào"
                else:
                    vao, _, loai_cu, ro, cu = truoc
                    if not ro or not cu:
                        ly_do = "thiếu đối chứng"
                    elif loai_cu != loai:
                        ly_do = "khác loại xe"
                    else:
                        lech = cv2.compareHist(np.float32(json.loads(cu)), mau, cv2.HISTCMP_BHATTACHARYYA)
                        if lech > 0.55:
                            ly_do = "khác màu"
            ma = db.execute(
                "INSERT INTO qua_cong(luc,huong,bien,chac,loai) VALUES (?,?,?,?,?)",
                (viet_gio(luc), huong, bien, int(chac and not ly_do), loai)).lastrowid
            db.execute("INSERT INTO doi_chieu VALUES(?,?,?,?,?)",
                       (ma, json.dumps(mau.tolist()), vao, lech, ly_do))
        return ma, ly_do

    def luu_anh(self, ma: int, anh: np.ndarray, anh_bien: np.ndarray) -> None:
        """Ảnh toàn cảnh và ảnh biển, mỗi ngày một thư mục."""
        with closing(self._mo()) as db:
            luc, huong = db.execute("SELECT luc, huong FROM qua_cong WHERE ma = ?", (ma,)).fetchone()
        k = CANH_ANH / max(anh.shape[:2])
        if k < 1:
            anh = cv2.resize(anh, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        ten = [f"anh/{luc[:10]}/{ma:07d}_{huong}{duoi}.jpg" for duoi in ("", "_bien")]
        try:
            (self.thu_muc / ten[0]).parent.mkdir(parents=True, exist_ok=True)
            for t, a in zip(ten, (anh, anh_bien)):
                ghi_anh(self.thu_muc / t, a)
        except (OSError, cv2.error) as e:  # đầy ổ đĩa thì mất ảnh chứ cổng vẫn phải chạy tiếp
            print(f"Không lưu được ảnh của dòng {ma}: {e}", flush=True)
            return
        self._chay("UPDATE qua_cong SET anh = ?, anh_bien = ? WHERE ma = ?", (*ten, ma))

    def doc_lai(self, ma: int, bien: str, chac: bool, loai: str) -> None:
        """Camera đọc rõ hơn. Dòng nào người trực đã sửa thì giữ nguyên."""
        self._chay("UPDATE qua_cong SET bien = ?, chac = ?, loai = ? WHERE ma = ? AND sua_tay = 0", (chuan_hoa(bien), int(chac), loai, ma))

    def sua(self, ma: int, bien: str) -> None:
        self._chay("UPDATE qua_cong SET bien = ?, chac = 1, sua_tay = 1 WHERE ma = ?", (chuan_hoa(bien), ma))

    def bo(self, ma: int) -> None:
        """Bỏ dòng ghi nhầm. Vẫn giữ trong tệp để còn tra lại được."""
        self._chay("UPDATE qua_cong SET bo = 1, sua_tay = 1 WHERE ma = ?", (ma,))

    def bang(self) -> pd.DataFrame:
        with closing(self._mo()) as db:
            b = pd.read_sql_query(
                "SELECT q.*, (d.ma IS NOT NULL AND q.chac=0) AS cho_duyet, COALESCE(d.ly_do, '') AS ly_do FROM qua_cong q "
                "LEFT JOIN doi_chieu d ON d.ma=q.ma WHERE q.bo=0 ORDER BY q.luc,q.ma", db)
        return b.astype({"chac": bool, "sua_tay": bool}).drop(columns="bo")

    def lan_truoc(self, ma: int) -> tuple[str, str] | None:
        """(hướng, lúc) của lần qua cổng ngay trước đó của cùng biển số."""
        with closing(self._mo()) as db:
            return db.execute(
                "SELECT t.huong, t.luc FROM qua_cong t JOIN qua_cong n ON n.ma = ? "
                "WHERE t.bien = n.bien AND t.bo = 0 AND (t.luc, t.ma) < (n.luc, n.ma) ORDER BY t.luc DESC, t.ma DESC LIMIT 1",
                (ma,),
            ).fetchone()

    def lan_cuoi(self, bien: str, tu: datetime) -> tuple[int, str] | None:
        """(số dòng, hướng) của lần qua cổng gần nhất của biển số này kể từ lúc tu."""
        with closing(self._mo()) as db:
            return db.execute(
                "SELECT ma, huong FROM qua_cong WHERE bien = ? AND bo = 0 AND luc >= ? ORDER BY luc DESC, ma DESC LIMIT 1", (bien, viet_gio(tu))
            ).fetchone()

    def sao_luu(self, tep: Path):
        """Chụp nhất quán CSDL đang chạy, không ghi đè bản cũ. Không bao gồm thư mục ảnh."""
        tep.touch(mode=0o600, exist_ok=False)
        with closing(self._mo()) as db, closing(sqlite3.connect(tep)) as ban:
            db.backup(ban)
            if ban.execute("PRAGMA integrity_check").fetchone() != ("ok",):
                raise RuntimeError("Sao lưu không đạt kiểm tra toàn vẹn")

    def xoa_anh_cu(self, giu_ngay: int) -> None:
        """Xóa ảnh cũ hơn giu_ngay ngày cho khỏi đầy ổ đĩa, các dòng trong sổ vẫn còn."""
        moc = viet_gio(datetime.now() - timedelta(days=giu_ngay))[:10]
        for ngay in (self.thu_muc / "anh").glob("????-??-??"):
            if ngay.name < moc:
                shutil.rmtree(ngay, ignore_errors=True)


def ghep_luot(b: pd.DataFrame) -> pd.DataFrame:
    """Ghép lần vào với lần ra của cùng biển số. Cột ra trống và không có ghi chú là xe còn trong bãi."""
    luot: list[dict] = []
    trong_bai: dict[str, dict] = {}

    for r in b[b["bien"] != ""].itertuples():
        if getattr(r, "cho_duyet", False):
            # Chưa được duyệt thì không đóng hoặc thay phiên gửi xe đang có.
            vao = r.huong == "vao"
            luot.append(dict(bien=r.bien, loai=r.loai, vao=r.luc if vao else "", ra="" if vao else r.luc,
                             ghi_chu="chờ xác nhận", ma_vao=r.ma if vao else 0, ma_ra=0 if vao else r.ma))
            continue
        if r.huong == "vao":
            if r.bien in trong_bai:
                trong_bai[r.bien]["ghi_chu"] = "không thấy lúc ra"
            trong_bai[r.bien] = {"bien": r.bien, "loai": r.loai, "vao": r.luc, "ra": "", "ghi_chu": "", "ma_vao": r.ma, "ma_ra": 0, "chac": r.chac}
            luot.append(trong_bai[r.bien])
            continue
        d = trong_bai.pop(r.bien, None)
        if d is None:
            # Một trong hai lần đọc chưa chắc thì cho lệch một ký tự, miễn là chỉ có đúng một xe như vậy.
            gan = [k for k, v in trong_bai.items() if not (v["chac"] and r.chac) and khoang_cach(k, r.bien) == 1]
            if len(gan) == 1:
                d = trong_bai.pop(gan[0])
                d["ghi_chu"] = f"lúc ra đọc là {r.bien}, nên xem lại ảnh"
        if d is None:
            giong = f", trong bãi có {gan[0]} gần giống" if (gan := [k for k in trong_bai if khoang_cach(k, r.bien) == 1]) else ""
            d = {"bien": r.bien, "loai": r.loai, "vao": "", "ghi_chu": "không thấy lúc vào" + giong, "ma_vao": 0}
            luot.append(d)
        d |= {"ra": r.luc, "ma_ra": r.ma}

    kq = pd.DataFrame(luot, columns=COT_LUOT)
    gui = pd.to_datetime(kq["ra"], errors="coerce") - pd.to_datetime(kq["vao"], errors="coerce")
    kq["phut"] = (gui.dt.total_seconds() // 60).astype("Int64")
    return kq


def con_trong_bai(luot: pd.DataFrame) -> pd.DataFrame:
    return luot[(luot["ra"] == "") & (luot["ghi_chu"] == "")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--so", type=Path, default=THU_MUC, help="thư mục sổ xe")
    ap.add_argument("--sao-luu", type=Path, help="sao lưu SQLite sang tệp mới")
    ap.add_argument("--xuat", type=Path, help="ghi tất cả các lượt ra tệp CSV")
    args = ap.parse_args()
    if not (args.so / "so_xe.db").is_file():
        raise SystemExit(f"Chưa có sổ trong {args.so}")

    so = SoXe(args.so)
    if args.sao_luu:
        try:
            so.sao_luu(args.sao_luu)
        except OSError as e:
            raise SystemExit(f"Không sao lưu được, cần tên tệp mới trong thư mục đã có: {e}") from None
        print(f"Đã sao lưu sổ vào {args.sao_luu}, thư mục ảnh thì chép riêng.")
    b = so.bang()
    luot = ghep_luot(b)
    trong = con_trong_bai(luot)
    print(f"{len(trong)} xe trong bãi, {(~b['chac']).sum()} lần qua cổng chưa đọc chắc")
    if len(trong):
        print(trong[["bien", "loai", "vao"]].to_string(index=False))
    if args.xuat:
        luot[COT_LUOT[:6]].assign(bien=luot["bien"].map(cho_excel)).to_csv(args.xuat, index=False, encoding="utf-8-sig")
        print(f"Đã ghi {args.xuat}")


if __name__ == "__main__":
    main()
