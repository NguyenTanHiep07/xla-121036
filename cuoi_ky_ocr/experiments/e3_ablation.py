from __future__ import annotations

import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parents[1])]

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.common import OUT, TIER_ORDER, load_manifest, summarize, write_table
from experiments.eval_main import get_eval_records
from shadow_ocr.metrics import bootstrap_ci_by_group

E3 = OUT / "e3_ablation"
CHAIN = [("B0_RAW", "P_NO_SWITCH"), ("P_NO_SWITCH", "P_CENTERED"), ("P_CENTERED", "P"), ("B3_FIXED", "P"),
         ("B2_SAUVOLA", "P"), ("MORPH", "P"), ("RETINEX", "P")]
ORDER = ["B0_RAW", "B1_OTSU", "B2_SAUVOLA", "B3_FIXED", "CLAHE", "RETINEX", "MORPH", "P_NO_SWITCH", "P_CENTERED", "P"]


def paired(df: pd.DataFrame, a: str, b: str, n_boot: int = 4000, seed: int = 121036) -> dict:
    A = df[df["method"] == a].set_index("line_id")
    B = df[df["method"] == b].set_index("line_id")
    if not A.index.is_unique or not B.index.is_unique or A.empty or set(A.index) != set(B.index):
        raise ValueError(f"Không ghép được một-một toàn bộ dòng giữa {a} và {b}.")
    B = B.loc[A.index]
    if not A[["doc_id", "ref_text", "n_ref"]].equals(B[["doc_id", "ref_text", "n_ref"]]):
        raise ValueError("Hai phương pháp dùng nhóm hoặc nhãn tham chiếu khác nhau.")
    differences = (B["dist"] - A["dist"]).to_numpy(float)
    weights = A["n_ref"].to_numpy(float)
    lo, hi = bootstrap_ci_by_group(differences, weights, A["doc_id"].to_numpy(), n_boot, seed)
    delta = differences.sum() / weights.sum()
    return {
        "so_sanh": f"{a} -> {b}",
        "n_dong": len(A),
        "sai->dung": int(((A["exact"] == 0) & (B["exact"] == 1)).sum()),
        "dung->sai": int(((A["exact"] == 1) & (B["exact"] == 0)).sum()),
        "dCER_%": 100 * delta,
        "CI95_dCER_%": f"[{100 * lo:+.2f}, {100 * hi:+.2f}]",
        "ket_luan": "cải thiện có ý nghĩa" if hi < 0 else ("xấu đi có ý nghĩa" if lo > 0 else "không phân biệt được"),
    }


def main() -> None:
    E3.mkdir(parents=True, exist_ok=True)
    df = get_eval_records()
    bnd = df[df["category"] == "boundary"]

    overall = summarize(bnd, ["method"])
    overall["method"] = pd.Categorical(overall["method"], ORDER, ordered=True)
    overall = overall.sort_values("method")
    md = write_table(overall, E3 / "e3_tong_hop_dong_bien", "E3 — Mọi phương pháp trên dòng bị biên bóng cắt (eval)")

    by_tier = summarize(df[df["method"].isin(ORDER)], ["method", "tier"])
    by_tier["method"] = pd.Categorical(by_tier["method"], ORDER, ordered=True)
    by_tier["tier"] = pd.Categorical(by_tier["tier"], TIER_ORDER, ordered=True)
    by_tier = by_tier.sort_values(["method", "tier"])
    pivot = by_tier.pivot(index="method", columns="tier", values="CER_%").reset_index()
    md += "\n" + write_table(pivot, E3 / "e3_CER_theo_tang", "CER (%) theo tầng — mọi phương pháp (eval)")

    pairs = pd.DataFrame([paired(bnd, a, b) for a, b in CHAIN])
    md += "\n" + write_table(pairs, E3 / "e3_so_cap", "So cặp từng dòng biên, ΔCER theo điểm phần trăm, CI 95% bootstrap theo mã cảnh OSR")

    # Different OSR scene IDs may show the same printed page.
    dev_texts = set(load_manifest("dev")["ref_text"])
    overlap = df.loc[df["ref_text"].isin(dev_texts), "doc_id"].unique()
    unseen = bnd.loc[~bnd["doc_id"].isin(overlap)]
    if not unseen.empty:
        sensitivity = summarize(unseen, ["method"])
        sensitivity["method"] = pd.Categorical(sensitivity["method"], ORDER, ordered=True)
        sensitivity = sensitivity.sort_values("method")
        md += "\n" + write_table(sensitivity, E3 / "e3_loai_canh_trung_noi_dung",
                                  "Phân tích độ nhạy — loại cả mã cảnh eval có nhãn trùng nguyên văn với dev")
        md += f"\nMã cảnh eval bị loại: {', '.join(sorted(overlap)) or 'không có'}.\n"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.5))
    o = overall.set_index("method")
    ax1.bar(o.index.astype(str), o["CER_%"], color=["#bbb"] * 7 + ["#9ecae1", "#4292c6", "#08519c"])
    ax1.set_ylabel("CER gộp (%)")
    ax1.set_title("CER trên dòng bị biên bóng cắt (eval)")
    ax1.tick_params(axis="x", rotation=45)
    ob = o.dropna(subset=["lech_nen_toi_%"])
    ax2.bar(ob.index.astype(str), ob["lech_nen_toi_%"], color="#d6604d")
    ax2.axhline(0, color="k", lw=0.8)
    ax2.set_ylabel("Trung vị (B_hat - B_true)/B_true, %")
    ax2.set_title("Sai lệch nền ở dải 20 px phía tối sát biên")
    ax2.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(E3 / "e3_ablation.png", dpi=120)
    plt.close(fig)

    (E3 / "README.md").write_text("# E3 — Ablation\n\n" + md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
