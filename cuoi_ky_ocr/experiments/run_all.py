from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = ["e2_params.py", "calibrate_dev.py", "eval_main.py", "e1_challenge.py", "e3_ablation.py", "e4_breakdown.py"]


def main() -> None:
    steps = STEPS[1:] if "--skip-e2" in sys.argv else STEPS
    if not (ROOT / "configs" / "predictions.yaml").exists():
        sys.exit("Thiếu configs/predictions.yaml — phải ghi dự đoán điểm gãy trước khi chạy eval.")
    for s in steps:
        print(f"\n===== {s} =====", flush=True)
        subprocess.run([sys.executable, str(ROOT / "experiments" / s)], check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
