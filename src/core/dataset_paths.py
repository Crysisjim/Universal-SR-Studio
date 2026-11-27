"""Read-only helpers for image folders and datasets created by LMDB Creator."""

import os
import re
from pathlib import Path


_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")
_LMDB_META_LINE = re.compile(r"(.+) \((\d+),\s*(\d+),\s*\d+\)(?:\s+.*)?")


def is_lmdb_path(path):
    if not isinstance(path, (str, os.PathLike)):
        return False
    return os.fspath(path).strip().rstrip("/\\").lower().endswith(".lmdb")


def lmdb_image_sizes(path):
    """Map creator manifest filenames to (width, height) without opening the DB."""
    root = Path(path)
    if not (root / "data.mdb").is_file():
        raise FileNotFoundError(str(root / "data.mdb"))
    sizes = {}
    with (root / "meta_info.txt").open(encoding="utf-8") as manifest:
        for line in manifest:
            entry = _LMDB_META_LINE.fullmatch(line.strip())
            if entry:
                name, height, width = entry.groups()
                sizes[name] = (int(width), int(height))
    return sizes


def count_dataset_images(path):
    """Count image files at the root or use an LMDB Creator manifest."""
    if is_lmdb_path(path):
        return len(lmdb_image_sizes(path))
    with os.scandir(path) as entries:
        return sum(entry.is_file() and entry.name.lower().endswith(_IMAGE_EXTS) for entry in entries)
