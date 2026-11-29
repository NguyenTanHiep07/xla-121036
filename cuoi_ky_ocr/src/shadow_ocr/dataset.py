from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OSR_ROOT = PROJECT_ROOT / "data" / "external" / "osr"
ORIENTATION_FILE = PROJECT_ROOT / "data" / "osr_orientation.json"
MANIFEST_FILE = PROJECT_ROOT / "data" / "osr_lines_manifest.csv"

_ROT = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


@dataclass(frozen=True)
class PairPaths:
    image_id: str
    doc_id: str
    shadow: Path
    gt: Path
    mask: Path


def list_pairs(root: Path = OSR_ROOT) -> list[PairPaths]:
    pairs = []
    for sp in sorted(root.glob("Control_Original0*/*.jpg")):
        part = sp.parent.name[-2:]
        pairs.append(
            PairPaths(
                image_id=sp.stem,
                doc_id=sp.stem.split("_")[0],
                shadow=sp,
                gt=root / f"Control_GT{part}" / sp.name,
                mask=root / f"Control_Mask{part}" / f"{sp.stem}.png",
            )
        )
    if not pairs:
        raise FileNotFoundError(f"Không thấy ảnh OSR trong {root}. Chạy: python scripts/download_osr.py")
    return pairs


def rotate(img: np.ndarray, deg: int) -> np.ndarray:
    angle = int(deg) % 360
    if angle not in _ROT:
        raise ValueError(f"Góc xoay phải là bội của 90°, nhận {deg}.")
    code = _ROT[angle]
    return img if code is None else cv2.rotate(img, code)


def load_orientation() -> dict[str, int]:
    return {k: int(v) for k, v in json.loads(ORIENTATION_FILE.read_text()).items()}


def load_pair(p: PairPaths, deg: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    s = cv2.imread(str(p.shadow), cv2.IMREAD_GRAYSCALE)
    g = cv2.imread(str(p.gt), cv2.IMREAD_GRAYSCALE)
    m = cv2.imread(str(p.mask), cv2.IMREAD_GRAYSCALE)
    if s is None or g is None or m is None:
        raise FileNotFoundError(p.shadow)
    return rotate(s, deg), rotate(g, deg), (rotate(m, deg) >= 128).astype(np.uint8)


def decode_image_bytes(raw: bytes) -> np.ndarray | None:
    if not raw:
        return None
    data = np.frombuffer(raw, np.uint8)
    try:
        if raw.startswith(b"\x89PNG\r\n\x1a\n"):
            im = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
            if im is not None and im.ndim == 3 and im.shape[2] == 4:
                maxv = 65535.0 if im.dtype == np.uint16 else 255.0
                alpha = im[:, :, 3:4].astype(np.float64) / maxv
                bgr = im[:, :, :3].astype(np.float64) / maxv * 255.0
                comp = np.clip(np.round(bgr * alpha + 255.0 * (1.0 - alpha)), 0, 255).astype(np.uint8)
                return cv2.cvtColor(comp, cv2.COLOR_BGR2GRAY)
        return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    except cv2.error:
        return None
