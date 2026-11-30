from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from experiments.common import DEFAULT_CONFIG, LOCKED_CONFIG, load_manifest
from shadow_ocr import ocr
from shadow_ocr.dataset import list_pairs, load_pair
from shadow_ocr.methods import build_methods, load_config
from shadow_ocr.metrics import levenshtein

METHODS = ["B0_RAW", "B2_SAUVOLA", "B3_FIXED", "MORPH", "P"]


def main() -> None:
    cfg_path = LOCKED_CONFIG if LOCKED_CONFIG.exists() else DEFAULT_CONFIG
    cfg = load_config(cfg_path)
    man = load_manifest()
    bnd = man[man["category"] == "boundary"]
    image_id = sys.argv[1] if len(sys.argv) > 1 else bnd[bnd["split"] == "eval"]["image_id"].value_counts().index[0]
    lines = bnd[bnd["image_id"] == image_id]
    if lines.empty:
        sys.exit(f"Ảnh {image_id!r} không có dòng biên trong manifest. Ví dụ hợp lệ: {bnd.iloc[0]['image_id']}")
    pair = next((p for p in list_pairs() if p.image_id == image_id), None)
    if pair is None:
        raise FileNotFoundError(f"Thiếu ảnh OSR {image_id}. Chạy: python scripts/download_osr.py")
    s, _, _ = load_pair(pair, int(lines["rotation"].iloc[0]))

    print(f"Ảnh {image_id} | cấu hình: {cfg_path.relative_to(ROOT)} | {len(lines)} dòng bị biên bóng cắt\n")
    fns = build_methods(cfg)
    outs = {m: fns[m](s)[0] for m in METHODS}
    totals = {m: [0, 0] for m in METHODS}
    for ln in lines.to_dict("records"):
        x, y, w, h = int(ln["x"]), int(ln["y"]), int(ln["w"]), int(ln["h"])
        y0, y1, x0, x1 = y, y + h, x, x + w
        print(f"[{ln['line_id']}] C={ln['C']:.2f}, viền {ln['penumbra_px']:.0f}px, góc {ln['angle_deg']:.0f}°")
        print(f"  {'NHÃN':11s}: {ln['ref_text']}")
        for m in METHODS:
            pred = ocr.read_line(outs[m][y0:y1, x0:x1])
            d = levenshtein(pred, ln['ref_text'])
            totals[m][0] += d
            totals[m][1] += len(ln['ref_text'])
            print(f"  {m:11s}: {pred}   {'✓' if d == 0 else f'✗ ({d} lỗi)'}")
        print()
    print("CER trên ảnh này: " + " | ".join(f"{m} {100 * a / max(b, 1):.1f}%" for m, (a, b) in totals.items()))

    out_dir = ROOT / "outputs" / "demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    try:
        panels = [("Ảnh có bóng (đầu vào)", s)] + [(f"{m}  (CER {100 * totals[m][0] / max(totals[m][1], 1):.1f}%)", outs[m]) for m in METHODS]
        for ax, (title, im) in zip(axes.ravel(), panels):
            ax.imshow(im, cmap="gray", vmin=0, vmax=255)
            for ln in lines.to_dict("records"):
                ax.add_patch(Rectangle((int(ln["x"]), int(ln["y"])), int(ln["w"]), int(ln["h"]), fill=False, ec="red", lw=0.8))
            ax.set_title(title)
            ax.axis("off")
        fig.suptitle(f"Demo trên ảnh thật OSR {image_id} (khung đỏ = dòng bị biên bóng cắt)")
        fig.tight_layout()
        path = out_dir / f"{image_id}.png"
        fig.savefig(path, dpi=100)
    finally:
        plt.close(fig)
    print(f"\nĐã lưu hình: {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
