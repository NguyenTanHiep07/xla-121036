from __future__ import annotations

import tempfile
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://raw.githubusercontent.com/BingshuCV/DocumentShadowRemoval/master/"
PARTS = ["Control_Original01", "Control_Original02", "Control_GT01", "Control_GT02", "Control_Mask01", "Control_Mask02"]
OUT = Path(__file__).resolve().parents[1] / "data" / "external" / "osr"


def complete(folder: Path, extension: str, count: int) -> bool:
    files = list(folder.glob(f"*{extension}"))
    return len(files) == count and all(path.stat().st_size > 0 for path in files)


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
            urllib.request.urlretrieve(BASE + zpath.name, zpath)
            with zipfile.ZipFile(zpath) as archive:
                for member in archive.infolist():
                    path = Path(member.filename)
                    if path.parent == Path(part) and path.suffix.lower() == extension:
                        archive.extract(member, stage)
            if not complete(stage / part, extension, count):
                raise ValueError(f"Gói {part} thiếu ảnh. Hãy chạy lại bước tải.")
            target.mkdir(exist_ok=True)
            for file in (stage / part).iterdir():
                file.replace(target / file.name)
    for suffix in ("01", "02"):
        ids = [{f.stem for f in (OUT / (prefix + suffix)).glob(pattern)}
               for prefix, pattern in [("Control_Original", "*.jpg"), ("Control_GT", "*.jpg"), ("Control_Mask", "*.png")]]
        if not ids[0] == ids[1] == ids[2]:
            raise ValueError(f"Mã ảnh, ảnh tham chiếu và mặt nạ khác nhau trong phần {suffix}.")
    lic = OUT / "LICENSE_OSR_AGPL-3.0.txt"
    if not lic.exists():
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            copy = Path(tmp) / "LICENSE"
            urllib.request.urlretrieve(BASE + "LICENSE", copy)
            copy.replace(lic)
    print(f"Đủ 237 bộ ba ảnh, ảnh tham chiếu và mặt nạ trong {OUT}")


if __name__ == "__main__":
    main()
