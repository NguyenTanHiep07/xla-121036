from __future__ import annotations

import json
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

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
    try:
        with Image.open(BytesIO(raw), formats=("JPEG", "PNG", "WEBP")) as source:
            if source.width * source.height > 64_000_000:
                raise ValueError("Ảnh vượt quá 64 megapixel. Hãy thu nhỏ rồi tải lại.")
            image = ImageOps.exif_transpose(source)
            if image.mode.startswith("I;16") or image.mode == "I":
                raw_px = np.asarray(image, dtype=np.int64)
                pixels = np.clip(raw_px, 0, 65535).astype(np.uint16)
                gray = (pixels >> 8).astype(np.uint8)
                if "transparency" in image.info:
                    gray[raw_px == int(image.info["transparency"])] = 255
                return gray
            if "A" in image.getbands() or "transparency" in image.info:
                rgba = image.convert("RGBA")
                paper = Image.new("L", image.size, 255)
                paper.paste(rgba.convert("L"), mask=rgba.getchannel("A"))
                return np.asarray(paper)
            return np.asarray(image.convert("L"))
    except Image.DecompressionBombError as error:
        raise ValueError("Ảnh vượt quá 64 megapixel. Hãy thu nhỏ rồi tải lại.") from error
    except (OSError, SyntaxError):
        return None
