from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from shadow_ocr import alternatives as alt
from shadow_ocr import baselines as bl
from shadow_ocr.proposed import p_method

Result = tuple[np.ndarray, np.ndarray | None, dict[str, np.ndarray]]


def _p(cfg: Mapping[str, Any], half: bool, switch: bool) -> Callable[[np.ndarray], Result]:
    return lambda g: p_method(g, copy.deepcopy(cfg["P"]), use_half_window=half, use_switch=switch)


def build_methods(cfg: Mapping[str, Any]) -> dict[str, Callable[[np.ndarray], Result]]:
    if not isinstance(cfg, Mapping):
        raise ValueError("Cấu hình phải là đối tượng ánh xạ từ khóa tới tham số.")
    snap = copy.deepcopy(dict(cfg))
    return {
        "B0_RAW": lambda g: bl.b0_raw(g),
        "B1_OTSU": lambda g: bl.b1_otsu(g),
        "B2_SAUVOLA": lambda g: bl.b2_sauvola(g, **snap["B2_SAUVOLA"]),
        "B3_FIXED": lambda g: bl.b3_fixed_window(g, **snap["B3_FIXED"]),
        "P": _p(snap, half=True, switch=True),
        "P_CENTERED": _p(snap, half=False, switch=True),
        "P_NO_SWITCH": _p(snap, half=True, switch=False),
        "MORPH": lambda g: alt.morph_bilateral(g, **snap["MORPH"]),
        "RETINEX": lambda g: alt.retinex(g, **dict(snap.get("RETINEX") or {})),
        "CLAHE": lambda g: alt.clahe(g, **dict(snap.get("CLAHE") or {})),
    }


BASELINES = ["B0_RAW", "B1_OTSU", "B2_SAUVOLA", "B3_FIXED"]
ABLATION = ["P_NO_SWITCH", "P_CENTERED", "P"]
ALTERNATIVES = ["MORPH", "RETINEX", "CLAHE"]


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Tệp cấu hình {path} phải chứa đối tượng YAML dạng từ điển.")
    return data
