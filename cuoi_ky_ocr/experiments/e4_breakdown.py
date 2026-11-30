from __future__ import annotations

import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parents[1])]

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml

from experiments.common import OUT, PROJECT_ROOT, load_locked_config, load_manifest, run_methods, summarize, write_table
from experiments.eval_main import get_eval_records
from shadow_ocr.metrics import corpus_cer

E4 = OUT / "e4_breakdown"
PRED = PROJECT_ROOT / "configs" / "predictions.yaml"
GAMMAS = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0]
BLURS = [0.0, 4.0, 8.0, 16.0, 32.0]


def part_a_angle(df: pd.DataFrame, theta_star: float) -> tuple[str, pd.DataFrame]:
    d = df[(df["category"] == "boundary") & df["method"].isin(["B3_FIXED", "P_CENTERED", "P", "MORPH"])].copy()
    bounds = {0.0, 10.0, 30.0, 45.01}
    if 0 < theta_star < 45:
        bounds.add(theta_star)
    d["goc"] = pd.cut(d["angle_deg"], sorted(bounds), right=False)
    tab = summarize(d, ["goc", "method"])
    piv = tab.pivot(index="goc", columns="method", values="lech_nen_toi_%")
    piv_cer = tab.pivot(index="goc", columns="method", values="CER_%")
    n = d.drop_duplicates("line_id").groupby("goc", observed=True).size()
    out = pd.DataFrame({"n_dong": n})
    for m in ["B3_FIXED", "P_CENTERED", "P", "MORPH"]:
        out[f"lech_{m}_%"] = piv[m]
    for m in ["P_CENTERED", "P"]:
        out[f"CER_{m}_%"] = piv_cer[m]
    out = out.reset_index()

    fig, ax = plt.subplots(figsize=(7, 4))
    try:
        for m in ["B3_FIXED", "P_CENTERED", "P", "MORPH"]:
            ax.plot(out["goc"].astype(str), out[f"lech_{m}_%"], marker="o", label=m)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xlabel("Góc biên bóng so với trục ảnh (độ)")
        ax.set_ylabel("Sai lệch nền phía tối (%)")
        ax.set_title(f"E4a — Sai lệch nền theo góc biên (dự đoán θ* = {theta_star:.1f}°)")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(E4 / "e4a_goc_bien.png", dpi=120)
    finally:
        plt.close(fig)
    return write_table(out, E4 / "e4a_goc_bien", "E4a — Theo góc biên bóng (quan sát, eval)"), out


def controlled_sweep(lines: pd.DataFrame, cfg: dict, key: str, values: list[float], methods: list[str], noise_ab: tuple[float, float]) -> pd.DataFrame:
    frames = []
    for v in values:
        print(f"E4 {key}={v:g} · {len(lines)} dòng", flush=True)
        if (key, v) in {("gamma", 1.0), ("blur", 0.0)}:
            original = get_eval_records()
            r = original[original["line_id"].isin(lines["line_id"]) & original["method"].isin(methods)].copy()
        else:
            r = run_methods(lines, [(m, m, cfg) for m in methods], degrade_spec={key: v}, noise_ab=noise_ab)
        r[key] = v
        frames.append(r)
    return pd.concat(frames, ignore_index=True)


def part_b_penumbra(lines: pd.DataFrame, cfg: dict, noise_ab: tuple[float, float]) -> tuple[str, pd.DataFrame]:
    raw = controlled_sweep(lines, cfg, "blur", BLURS, ["B3_FIXED", "P_CENTERED", "P", "MORPH"], noise_ab)
    rows = []
    for (b, m), g in raw.groupby(["blur", "method"]):
        rows.append({"blur_sigma": b, "method": m, "vien_chuyen_px_trung_vi": g["penumbra_run"].median(),
                     "CER_%": 100 * corpus_cer(g["pred"].fillna("").astype(str).tolist(), g["ref_text"].astype(str).tolist()),
                     "lech_nen_toi_%": 100 * g["dark_bias"].median()})
    tab = pd.DataFrame(rows)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4))
    try:
        for m, g in tab.groupby("method"):
            g = g.sort_values("blur_sigma")
            a1.plot(g["vien_chuyen_px_trung_vi"], g["lech_nen_toi_%"], marker="o", label=m)
            a2.plot(g["vien_chuyen_px_trung_vi"], g["CER_%"], marker="o", label=m)
        a1.set_ylabel("Sai lệch nền phía tối (%)")
        a2.set_ylabel("CER gộp (%)")
        for a in (a1, a2):
            a.set_xlabel("Độ rộng viền chuyển W (px, đo lại sau khi làm rộng)")
            a.grid(alpha=0.3)
            a.legend()
        fig.suptitle("E4b — Làm rộng viền chuyển có kiểm soát trên ảnh thật (eval, dòng bị biên cắt)")
        fig.tight_layout()
        fig.savefig(E4 / "e4b_vien_chuyen.png", dpi=120)
    finally:
        plt.close(fig)
    return write_table(tab, E4 / "e4b_vien_chuyen", "E4b — Làm rộng viền chuyển (có kiểm soát)"), tab


def part_c_depth(lines: pd.DataFrame, cfg: dict, noise_ab: tuple[float, float], cer_break: float) -> tuple[str, pd.DataFrame, dict]:
    raw = controlled_sweep(lines, cfg, "gamma", GAMMAS, ["B2_SAUVOLA", "B3_FIXED", "P", "MORPH"], noise_ab)
    rows = []
    for (gm, m), g in raw.groupby(["gamma", "method"]):
        rows.append({"gamma": gm, "method": m, "C_trung_binh": g["C_run"].mean(),
                     "CER_%": 100 * corpus_cer(g["pred"].fillna("").astype(str).tolist(), g["ref_text"].astype(str).tolist()),
                     "dong_dung_%": 100 * g["exact"].mean()})
    tab = pd.DataFrame(rows)
    breaks = {}
    for m, g in tab.groupby("method"):
        g = g.sort_values("gamma")
        over = g[g["CER_%"] > cer_break]
        breaks[m] = None if over.empty else float(over["C_trung_binh"].iloc[0])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    try:
        for m, g in tab.groupby("method"):
            g = g.sort_values("gamma")
            ax.plot(g["C_trung_binh"], g["CER_%"], marker="o", label=m)
        ax.axhline(cer_break, color="r", ls="--", lw=0.8, label=f"ngưỡng gãy {cer_break:.0f}%")
        ax.set_xlabel("C trung bình của các dòng (đo lại sau khi làm đậm)")
        ax.set_ylabel("CER gộp (%)")
        ax.set_title("E4c — Làm đậm bóng có kiểm soát trên ảnh thật (eval, dòng bị biên cắt)")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(E4 / "e4c_do_dam.png", dpi=120)
    finally:
        plt.close(fig)
    return write_table(tab, E4 / "e4c_do_dam", "E4c — Làm đậm bóng (có kiểm soát)"), tab, breaks


def main() -> None:
    E4.mkdir(parents=True, exist_ok=True)
    pred = yaml.safe_load(PRED.read_text(encoding="utf-8"))
    cal = yaml.safe_load((OUT / "calibration_dev.yaml").read_text(encoding="utf-8"))
    noise_ab = (float(cal["noise_A"]), float(cal["noise_B"]))
    cfg = load_locked_config()
    df = get_eval_records()
    lines = load_manifest("eval")
    bnd_lines = lines[lines["category"] == "boundary"]

    md_a, tab_a = part_a_angle(df, float(pred["theta_star_deg"]))
    md_b, tab_b = part_b_penumbra(bnd_lines, cfg, noise_ab)
    md_c, tab_c, breaks = part_c_depth(bnd_lines, cfg, noise_ab, float(pred["break_cer_percent"]))

    lo, hi = pred["depth_break_C_range"]
    obs = breaks.get("P")
    curve = tab_c[tab_c["method"] == "P"].sort_values("gamma")
    under = curve.loc[curve["CER_%"].gt(pred["break_cer_percent"]).cumsum().eq(0), "C_trung_binh"]
    last_under = float(under.iloc[-1]) if not under.empty else None
    if obs is None:
        verdict = "chưa vượt ngưỡng trong dải đã thử"
    elif obs < lo:
        verdict = "vượt ngưỡng sớm hơn dự đoán"
    elif last_under is not None and last_under >= hi:
        verdict = "vượt ngưỡng muộn hơn dự đoán"
    elif last_under is not None and last_under >= lo and obs <= hi:
        verdict = "nằm trong khoảng dự đoán"
    else:
        verdict = "khoảng giữa hai mức đo tương thích với dự đoán, chưa xác định được ngưỡng chính xác"
    md = md_a + "\n" + md_b + "\n" + md_c
    md += "\n### Đối chiếu điểm gãy theo độ đậm\n\n"
    md += f"- Dự đoán (viết trước): C* trong [{lo:.3f}, {hi:.3f}] (ngưỡng gãy: CER > {pred['break_cer_percent']}%).\n"
    md += "- Quan sát (C trung bình tại mức làm đậm đầu tiên vượt ngưỡng): " + ", ".join(
        f"{m}: {'—' if v is None else f'{v:.3f}'}" for m, v in breaks.items()) + "\n"
    if obs is not None and last_under is not None:
        md += f"- Hai mức liên tiếp của P kẹp lần vượt ngưỡng đầu tiên: ({last_under:.4f}, {obs:.4f}].\n"
    md += f"- Kết luận cho P: **{verdict}**.\n"
    (E4 / "README.md").write_text("# E4 — Điểm gãy\n\n" + md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
