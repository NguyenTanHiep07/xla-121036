from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml

from shadow_ocr import alternatives as alt
from shadow_ocr import baselines as bl
from shadow_ocr.proposed import p_method

Result = tuple[np.ndarray, np.ndarray | None, dict[str, np.ndarray]]


def _p(cfg: dict[str, Any], half: bool, switch: bool) -> Callable[[np.ndarray], Result]:
    return lambda g: p_method(g, cfg["P"], use_half_window=half, use_switch=switch)


def build_methods(cfg: dict[str, Any]) -> dict[str, Callable[[np.ndarray], Result]]:
    return {
        "B0_RAW": lambda g: bl.b0_raw(g),
        "B1_OTSU": lambda g: bl.b1_otsu(g),
        "B2_SAUVOLA": lambda g: bl.b2_sauvola(g, **cfg["B2_SAUVOLA"]),
        "B3_FIXED": lambda g: bl.b3_fixed_window(g, **cfg["B3_FIXED"]),
        "P": _p(cfg, half=True, switch=True),
        "P_CENTERED": _p(cfg, half=False, switch=True),
        "P_NO_SWITCH": _p(cfg, half=True, switch=False),
        "MORPH": lambda g: alt.morph_bilateral(g, **cfg["MORPH"]),
        "RETINEX": lambda g: alt.retinex(g),
        "CLAHE": lambda g: alt.clahe(g),
    }


BASELINES = ["B0_RAW", "B1_OTSU", "B2_SAUVOLA", "B3_FIXED"]
ABLATION = ["P_NO_SWITCH", "P_CENTERED", "P"]
ALTERNATIVES = ["MORPH", "RETINEX", "CLAHE"]


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)
