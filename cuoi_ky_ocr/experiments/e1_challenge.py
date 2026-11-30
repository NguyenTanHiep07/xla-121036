from __future__ import annotations

import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parents[1])]

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.common import OUT, TIER_ORDER, load_locked_config, summarize, write_table
from experiments.eval_main import get_eval_records
from shadow_ocr.dataset import list_pairs, load_pair
from shadow_ocr.methods import BASELINES, build_methods

E1 = OUT / "e1_challenge"


def confound_table(lines: pd.DataFrame) -> pd.DataFrame:
    g = lines.assign(n_chars=lines["ref_text"].str.len()).groupby("tier")
    tab = pd.DataFrame(
        {
            "n_dong": g.size(),
            "n_anh": g["image_id"].nunique(),
            "n_tai_lieu": g["doc_id"].nunique(),
            "C_trung_binh": g["C"].mean(),
            "cao_dong_px": g["h"].median(),
            "do_net_GT(Laplace var)": g["gt_sharpness"].median(),
            "do_tin_nhan": g["ref_conf"].median(),
            "so_ky_tu": g["n_chars"].median(),
            "vien_chuyen_px": g["penumbra_px"].median(),
            "goc_bien_do": g["angle_deg"].median(),
        }
    )
    return tab.reindex([t for t in TIER_ORDER if t in tab.index]).reset_index()


def same_line_pairs(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in BASELINES:
        d = df[df["method"] == m]
        means = d.pivot_table(index=["doc_id", "ref_text"], columns="category", values="dist", aggfunc="mean")
        common = means.reindex(columns=["lit", "boundary"]).dropna()
        if common.empty:
            continue
        l_d, b_d = common["lit"].sum(), common["boundary"].sum()
        n = sum(len(text) for text in common.index.get_level_values("ref_text"))
        rows.append({"method": m, "so_cap_dong": len(common), "CER_khi_sang_%": 100 * l_d / n, "CER_khi_bien_cat_%": 100 * b_d / n})
    return pd.DataFrame(rows)


def failure_figure(df: pd.DataFrame, cfg: dict) -> list[str]:
    d = df[(df["category"] == "boundary") & df["method"].isin(["B2_SAUVOLA", "B3_FIXED"])]
    fails = d[d["dist"] > 0].sort_values("dist", ascending=False).drop_duplicates("doc_id").head(4)
    picked = fails["line_id"].tolist()
    if not picked:
        return []
    pairs = {p.image_id: p for p in list_pairs()}
    methods = build_methods(cfg)
    fig, axes = plt.subplots(len(picked), 5, figsize=(22, 2.4 * len(picked)))
    try:
        axes = np.atleast_2d(axes)
        for r, lid in enumerate(picked):
            ln = df[(df["line_id"] == lid)].iloc[0]
            s, g, _ = load_pair(pairs[ln["image_id"]], int(ln["rotation"]))
            x, y, w, h = int(ln["x"]), int(ln["y"]), int(ln["w"]), int(ln["h"])
            crop = (slice(y, y + h), slice(x, x + w))
            preds = {m: df[(df["line_id"] == lid) & (df["method"] == m)]["pred"].iloc[0] for m in ["B1_OTSU", "B2_SAUVOLA", "B3_FIXED"]}
            panels = [
                ("Không bóng: " + ln["ref_text"], g[crop]),
                (f"Có bóng (C={ln['C']:.2f}, viền {ln['penumbra_px']:.0f}px, góc {ln['angle_deg']:.0f}°)", s[crop]),
            ] + [(f"{m}: {preds[m]}", methods[m](s)[0][crop]) for m in ["B1_OTSU", "B2_SAUVOLA", "B3_FIXED"]]
            for c, (title, im) in enumerate(panels):
                axes[r, c].imshow(im, cmap="gray", vmin=0, vmax=255)
                axes[r, c].set_title(title[:70], fontsize=8)
                axes[r, c].axis("off")
        fig.suptitle("E1 — Ca thất bại tiêu biểu của baseline (eval, dòng bị biên bóng cắt)", fontsize=12)
        fig.tight_layout()
        fig.savefig(E1 / "e1_ca_that_bai.png", dpi=110)
    finally:
        plt.close(fig)
    return picked


def curve_figure(tab: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    try:
        for m in BASELINES:
            t = tab[tab["method"] == m].set_index("tier").reindex(TIER_ORDER)
            ax.plot(TIER_ORDER, t["CER_%"], marker="o", label=m)
        ax.set_ylabel("CER gộp (%)")
        ax.set_xlabel("Tầng (lit = không bóng, inside = trọn trong bóng, T1–T3 = biên bóng cắt, C tăng dần)")
        ax.set_yscale("symlog", linthresh=1)
        ax.grid(alpha=0.3)
        ax.legend()
        ax.set_title("E1 — CER của baseline theo tầng (eval)")
        fig.tight_layout()
        fig.savefig(E1 / "e1_duong_cong_baseline.png", dpi=120)
    finally:
        plt.close(fig)


def main() -> None:
    E1.mkdir(parents=True, exist_ok=True)
    df = get_eval_records()
    base = df[df["method"].isin(BASELINES)]
    tab = summarize(base, ["method", "tier"])
    tab["tier"] = pd.Categorical(tab["tier"], TIER_ORDER, ordered=True)
    tab = tab.sort_values(["method", "tier"])
    md = write_table(tab, E1 / "e1_baseline_theo_tang", "E1 — Baseline theo tầng cường độ C (eval)")
    lines = df.drop_duplicates("line_id")
    md += "\n" + write_table(confound_table(lines), E1 / "e1_bien_nhieu_theo_tang", "Kiểm tra biến nhiễu giữa các tầng (eval)")
    md += "\n" + write_table(same_line_pairs(df), E1 / "e1_cung_dong_sang_vs_bien", "Đối chứng cùng dòng chữ: khi sáng vs khi bị biên bóng cắt")
    curve_figure(tab)
    picked = failure_figure(df, load_locked_config())
    md += f"\nCa thất bại minh họa: {', '.join(picked)} (hình `e1_ca_that_bai.png`).\n"
    (E1 / "README.md").write_text("# E1 — Chứng cứ thách thức\n\n" + md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
