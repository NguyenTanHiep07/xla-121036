from __future__ import annotations

import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://raw.githubusercontent.com/BingshuCV/DocumentShadowRemoval/master/"
PARTS = ["Control_Original01", "Control_Original02", "Control_GT01", "Control_GT02", "Control_Mask01", "Control_Mask02"]
OUT = Path(__file__).resolve().parents[1] / "data" / "external" / "osr"
TIMEOUT_SEC = 60


def complete(folder: Path, extension: str, count: int) -> bool:
    if not folder.is_dir():
        return False
    files = list(folder.glob(f"*{extension}"))
    return len(files) == count and all(path.is_file() and path.stat().st_size > 0 for path in files)


def _download(url: str, destination: Path) -> None:
    with urllib.request.urlopen(url, timeout=TIMEOUT_SEC) as response, destination.open("wb") as out:
        shutil.copyfileobj(response, out)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for part in PARTS:
        target = OUT / part
        extension = ".png" if "Mask" in part else ".jpg"
        count = 115 if part.endswith("01") else 122
        if complete(target, extension, count):
            print(f"Đã có {part} ({count} ảnh)")
            continue
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            stage = Path(tmp)
            zpath = stage / f"{part}.zip"
            print("Tải", zpath.name, flush=True)
            _download(BASE + zpath.name, zpath)
            with zipfile.ZipFile(zpath) as archive:
                for member in archive.infolist():
                    path = Path(member.filename)
                    if not member.is_dir() and path.parent == Path(part) and path.suffix.lower() == extension:
                        archive.extract(member, stage)
            if not complete(stage / part, extension, count):
                raise ValueError(f"Gói {part} thiếu ảnh. Hãy chạy lại bước tải.")
            target.mkdir(exist_ok=True)
            fresh_names: set[str] = set()
            for file in (stage / part).iterdir():
                if file.is_file():
                    fresh_names.add(file.name)
                    file.replace(target / file.name)
            for existing in target.glob(f"*{extension}"):
                if existing.name not in fresh_names and existing.is_file():
                    existing.unlink()
    for suffix in ("01", "02"):
        ids = [{f.stem for f in (OUT / (prefix + suffix)).glob(pattern)}
               for prefix, pattern in [("Control_Original", "*.jpg"), ("Control_GT", "*.jpg"), ("Control_Mask", "*.png")]]
        if not ids[0] == ids[1] == ids[2]:
            raise ValueError(f"Mã ảnh, ảnh tham chiếu và mặt nạ khác nhau trong phần {suffix}.")
    lic = OUT / "LICENSE_OSR_AGPL-3.0.txt"
    if not lic.is_file() or lic.stat().st_size == 0:
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            copy = Path(tmp) / "LICENSE"
            _download(BASE + "LICENSE", copy)
            copy.replace(lic)
    print(f"Đủ 237 bộ ba ảnh, ảnh tham chiếu và mặt nạ trong {OUT}")


if __name__ == "__main__":
    main()
