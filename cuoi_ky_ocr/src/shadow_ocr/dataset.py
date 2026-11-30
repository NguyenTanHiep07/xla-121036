from __future__ import annotations

import json
import struct
import warnings
import zlib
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
MAX_IMAGE_PIXELS = 64_000_000
_TOO_LARGE_MSG = "Ảnh vượt quá 64 megapixel. Hãy thu nhỏ rồi tải lại."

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
        part = sp.parent.name.removeprefix("Control_Original")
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
    if isinstance(deg, bool) or not isinstance(deg, (int, np.integer)):
        raise ValueError(f"Góc xoay phải là bội của 90°, nhận {deg}.")
    angle = int(deg) % 360
    if angle not in _ROT:
        raise ValueError(f"Góc xoay phải là bội của 90°, nhận {deg}.")
    if not img.size:
        raise ValueError("Ảnh cần xoay không được rỗng.")
    code = _ROT[angle]
    return img if code is None else cv2.rotate(img, code)


def load_orientation() -> dict[str, int]:
    return {k: int(v) for k, v in json.loads(ORIENTATION_FILE.read_text(encoding="utf-8")).items()}


def load_pair(p: PairPaths, deg: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    s = cv2.imread(str(p.shadow), cv2.IMREAD_GRAYSCALE)
    if s is None:
        raise FileNotFoundError(p.shadow)
    g = cv2.imread(str(p.gt), cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise FileNotFoundError(p.gt)
    m = cv2.imread(str(p.mask), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(p.mask)
    if s.shape != g.shape or s.shape != m.shape:
        raise ValueError(f"Kích thước ảnh bóng, tham chiếu và mặt nạ không khớp: {p.image_id}.")
    return rotate(s, deg), rotate(g, deg), (rotate(m, deg) >= 128).astype(np.uint8)


def _parse_16bit_transparency(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, bytes) and len(value) == 2:
        return int.from_bytes(value, "big")
    return None


def decode_image_bytes(raw: bytes) -> np.ndarray | None:
    if not raw:
        return None
    too_large = False
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, module=r"PIL\.TiffImagePlugin")
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(raw), formats=("JPEG", "PNG", "WEBP")) as source:
                if source.width <= 0 or source.height <= 0:
                    return None
                if source.width * source.height > MAX_IMAGE_PIXELS:
                    too_large = True
                else:
                    image: Image.Image = source
                    try:
                        image = ImageOps.exif_transpose(source)
                    except (OSError, SyntaxError, ValueError, TypeError, KeyError, IndexError, ZeroDivisionError, struct.error):
                        image = source
                    try:
                        if image.mode.startswith("I;16") or image.mode == "I":
                            raw_px = np.asarray(image, dtype=np.int64)
                            pixels = np.clip(raw_px, 0, 65535).astype(np.uint16)
                            gray = (pixels >> 8).astype(np.uint8)
                            tr = _parse_16bit_transparency(image.info.get("transparency"))
                            if tr is not None:
                                gray[raw_px == tr] = 255
                            return gray
                        if "A" in image.getbands() or "transparency" in image.info:
                            rgba = image.convert("RGBA")
                            paper = Image.new("L", image.size, 255)
                            paper.paste(rgba.convert("L"), mask=rgba.getchannel("A"))
                            return np.array(paper, dtype=np.uint8, copy=True)
                        return np.array(image.convert("L"), dtype=np.uint8, copy=True)
                    finally:
                        if image is not source:
                            image.close()
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise ValueError(_TOO_LARGE_MSG) from error
    except (OSError, SyntaxError, ValueError, TypeError, struct.error, zlib.error):
        return None
    if too_large:
        raise ValueError(_TOO_LARGE_MSG)
    return None
