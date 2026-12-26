from __future__ import annotations

from pathlib import Path


def tim_nguon(nguon: str | None, bo_kaggle: str) -> Path:
    if nguon:
        p = Path(nguon)
        if not p.is_dir():
            raise FileNotFoundError(f"Không có thư mục {p}")
        return p
    # Trên Kaggle, kagglehub gắn thẳng bộ ảnh vào notebook, không tải lại.
    import kagglehub

    return Path(kagglehub.dataset_download(bo_kaggle))
