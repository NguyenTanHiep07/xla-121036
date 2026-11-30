from __future__ import annotations

import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parents[1])]

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from experiments.common import DEFAULT_CONFIG, LOCKED_CONFIG, OUT, load_manifest, run_methods, summarize, with_overrides, write_table
from shadow_ocr.dataset import list_pairs, load_pair
from shadow_ocr.methods import build_methods, load_config
from shadow_ocr.physics import illumination_maps

E2 = OUT / "e2_params"

SWEEPS: dict[str, tuple[str, str, list]] = {
    "P.w_large": ("P", "w_large", [25, 39, 61]),
    "P.w_small": ("P", "w_small", [9, 17, 25]),
    "P.q": ("P", "q", [80.0, 90.0, 95.0]),
    "P.tau_high": ("P", "tau_high", [1.2, 2.4, 4.8]),
    "B2_SAUVOLA.radius": ("B2_SAUVOLA", "radius", [8, 15, 25]),
    "B2_SAUVOLA.k": ("B2_SAUVOLA", "k", [0.1, 0.2, 0.34]),
    "B3_FIXED.window": ("B3_FIXED", "window", [21, 39, 61]),
    "MORPH.kernel": ("MORPH", "kernel", [7, 11, 17, 25]),
}
METHOD_OF = {"P": "P", "B2_SAUVOLA": "B2_SAUVOLA", "B3_FIXED": "B3_FIXED", "MORPH": "MORPH"}


def pick(tab: pd.DataFrame) -> pd.Series:
    best_cer = tab["CER_%"].min()
    tied = tab[tab["CER_%"] <= best_cer + 0.1].copy()
    tied["abs_bias"] = tied["lech_nen_toi_%"].abs().fillna(np.inf)
    return tied.sort_values(["abs_bias", "ms_trang"]).iloc[0]


def figure_intermediates(cfg: dict, dev: pd.DataFrame) -> None:
    img_id = dev[dev["category"] == "boundary"]["image_id"].value_counts().index[0]
    rot = int(dev[dev["image_id"] == img_id]["rotation"].iloc[0])
    pair = next(p for p in list_pairs() if p.image_id == img_id)
    s, g, mask = load_pair(pair, rot)
    maps = illumination_maps(s, g, mask)
    out_p, b_p, inter = build_methods(cfg)["P"](s)
    out_b3, b_b3, _ = build_methods(cfg)["B3_FIXED"](s)
    panels = [
        ("Ảnh có bóng (đầu vào)", s, "gray"),
        ("B1: L_large (cửa sổ lớn, P_q)", inter["1_L_large"], "gray"),
        ("B2: L_small (min 4 nửa cửa sổ)", inter["2_L_small"], "gray"),
        ("B3: |Sobel| trên P_72 (dò biên)", inter["3_boundary_grad"], "magma"),
        ("B3: trọng số chuyển w", inter["3_switch_weight"], "viridis"),
        ("B4: B_hat của P", b_p, "gray"),
        ("Nền thật B_true (từ cặp ảnh)", maps.b_true, "gray"),
        ("Sai số B_hat-B_true: B3 (đối xứng)", (b_b3 - maps.b_true) / np.maximum(maps.b_true, 1), "coolwarm"),
        ("Sai số B_hat-B_true: P", (b_p - maps.b_true) / np.maximum(maps.b_true, 1), "coolwarm"),
        ("Đầu ra B3", out_b3, "gray"),
        ("Đầu ra P", out_p, "gray"),
        ("Ảnh không bóng (chỉ để tham chiếu)", g, "gray"),
    ]
    fig, axes = plt.subplots(4, 3, figsize=(15, 13))
    try:
        for ax, (title, im, cmap) in zip(axes.ravel(), panels):
            kw = {"vmin": -0.5, "vmax": 0.5} if cmap == "coolwarm" else {}
            ax.imshow(im, cmap=cmap, **kw)
            ax.set_title(title, fontsize=10)
            ax.axis("off")
        fig.suptitle(f"E2 — Ảnh trung gian từng bước của P (dev, ảnh {img_id})", fontsize=13)
        fig.tight_layout()
        fig.savefig(E2 / "e2_anh_trung_gian_P.png", dpi=110)
    finally:
        plt.close(fig)


def figure_sweep_crops(cfg_base: dict, dev: pd.DataFrame, sweep_tab: pd.DataFrame) -> None:
    bnd = dev[(dev["category"] == "boundary") & (dev["C"] > 0.5)].sort_values("angle_deg")
    ln = bnd.iloc[len(bnd) // 4]
    pair = next(p for p in list_pairs() if p.image_id == ln["image_id"])
    s, _, _ = load_pair(pair, int(ln["rotation"]))
    x, y, w, h = int(ln["x"]), int(ln["y"]), int(ln["w"]), int(ln["h"])
    m = 25
    ys, xs = slice(max(0, y - m), y + h + m), slice(max(0, x - m), x + w + m)
    for is_proposed, filename in [(True, "e2_anh_theo_gia_tri"), (False, "e2_anh_tham_so_doi_chung")]:
        sweeps = [sid for sid in SWEEPS if sid.startswith("P.") == is_proposed]
        columns = 1 + max(len(SWEEPS[sid][2]) for sid in sweeps)
        fig, axes = plt.subplots(len(sweeps), columns, figsize=(4 * columns, 2.2 * len(sweeps)))
        try:
            axes = np.atleast_2d(axes)
            for r, sid in enumerate(sweeps):
                key, par, values = SWEEPS[sid]
                axes[r, 0].imshow(s[ys, xs], cmap="gray", vmin=0, vmax=255)
                axes[r, 0].set_title(f"{ln['line_id']} · C={ln['C']:.2f}", fontsize=9)
                for c, v in enumerate(values, start=1):
                    config = with_overrides(cfg_base, key, **{par: v})
                    out, _, _ = build_methods(config)[METHOD_OF[key]](s)
                    row = sweep_tab[(sweep_tab["sweep"] == sid) & (sweep_tab["value"] == str(v))].iloc[0]
                    axes[r, c].imshow(out[ys, xs], cmap="gray", vmin=0, vmax=255)
                    axes[r, c].set_title(f"{sid}={v} · CER dev {row['CER_%']:.2f}%", fontsize=9)
                for ax in axes[r]:
                    ax.axis("off")
            fig.suptitle("E2 — Cùng một dòng minh họa, CER gộp trên toàn bộ dòng biên của dev")
            fig.tight_layout()
            fig.savefig(E2 / f"{filename}.png", dpi=110)
        finally:
            plt.close(fig)


def main() -> None:
    E2.mkdir(parents=True, exist_ok=True)
    base = load_config(DEFAULT_CONFIG)
    dev = load_manifest("dev")

    specs = []
    for sid, (key, par, vals) in SWEEPS.items():
        for v in vals:
            specs.append((f"{sid}={v}", METHOD_OF[key], with_overrides(base, key, **{par: v})))
    df = run_methods(dev, specs)

    bnd = df[df["category"] == "boundary"]
    tab = summarize(bnd, ["method"])
    tab[["sweep", "value"]] = tab["method"].str.split("=", n=1, expand=True)
    tab = tab[["sweep", "value", "n_dong", "n_anh", "CER_%", "CER_CI95_%", "dong_dung_%", "lech_nen_toi_%", "ms_trang"]]

    locked = yaml.safe_load(yaml.safe_dump(base))
    chosen = []
    for sid, (key, par, vals) in SWEEPS.items():
        best = pick(tab[tab["sweep"] == sid])
        v = type(vals[0])(float(best["value"])) if isinstance(vals[0], (int, float)) else best["value"]
        locked[key][par] = v
        chosen.append({"sweep": sid, "chon": v, "CER_%": best["CER_%"], "lech_nen_toi_%": best["lech_nen_toi_%"]})
    tab["chon"] = tab.apply(lambda r: "<-- khóa" if any(c["sweep"] == r["sweep"] and str(c["chon"]) == r["value"] for c in chosen) else "", axis=1)
    md = write_table(tab, E2 / "e2_sweep_table", "E2 — Khảo sát tham số trên dev (chỉ dòng bị biên bóng cắt)")

    check = run_methods(dev, [(k, k, locked) for k in ["B2_SAUVOLA", "B3_FIXED", "P_CENTERED", "P", "MORPH"]])
    chk = summarize(check[check["category"] == "boundary"], ["method"])
    md += "\n" + write_table(chk, E2 / "e2_locked_check_dev", "Kiểm tra tổ hợp tham số đã khóa trên dev")

    LOCKED_CONFIG.write_text(
        yaml.safe_dump(locked, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    (E2 / "README.md").write_text("# E2 — Khảo sát tham số (dev)\n\n" + md, encoding="utf-8")
    figure_intermediates(locked, dev)
    figure_sweep_crops(base, dev, tab)
    print(md)
    print("Đã khóa:", LOCKED_CONFIG)


if __name__ == "__main__":
    main()
