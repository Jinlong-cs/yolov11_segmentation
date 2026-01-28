"""Simple dataset/dataloader registry in DStereoPlus-style."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Iterable, List, Optional


DATASET_REGISTRY = {}
DATALOADER_REGISTRY = {}


def register_dataset(name: str | None = None):
    def _wrap(cls):
        key = name or cls.__name__
        DATASET_REGISTRY[key] = cls
        return cls

    return _wrap


def register_dataloader(name: str | None = None):
    def _wrap(cls):
        key = name or cls.__name__
        DATALOADER_REGISTRY[key] = cls
        return cls

    return _wrap


def build_dataset(cfg: dict) -> Any:
    if not isinstance(cfg, dict):
        raise ValueError("dataset cfg must be a dict")
    dtype = cfg.get("type")
    if not dtype:
        raise ValueError("dataset cfg missing 'type'")
    cls = DATASET_REGISTRY.get(dtype)
    if cls is None:
        raise KeyError(f"Unknown dataset type: {dtype}")
    args = {k: v for k, v in cfg.items() if k != "type"}
    return cls(**args)


def build_dataloader(cfg: dict) -> Any:
    if not isinstance(cfg, dict):
        raise ValueError("dataloader cfg must be a dict")
    ltype = cfg.get("type")
    if not ltype:
        raise ValueError("dataloader cfg missing 'type'")
    cls = DATALOADER_REGISTRY.get(ltype)
    if cls is None:
        raise KeyError(f"Unknown dataloader type: {ltype}")
    args = {k: v for k, v in cfg.items() if k != "type"}
    dataset_cfg = args.pop("dataset", None)
    if dataset_cfg is not None:
        args["dataset"] = build_dataset(dataset_cfg)
    return cls(**args)


def get_image_paths_from_dataset(dataset: Any) -> List[Path]:
    if hasattr(dataset, "image_paths"):
        return [Path(p) for p in dataset.image_paths()]

    paths: List[Path] = []
    try:
        n = len(dataset)
    except Exception:
        n = 0

    for i in range(n):
        item = dataset[i]
        if isinstance(item, dict):
            p = item.get("image") or item.get("path") or item.get("img")
        elif isinstance(item, (list, tuple)) and item:
            p = item[0]
        else:
            p = item
        if p is None:
            continue
        paths.append(Path(p))
    return paths


def yolo_label_path(img_path: Path) -> Path:
    parts = list(img_path.parts)
    if "images" in parts:
        idx = len(parts) - 1 - list(reversed(parts)).index("images")
        parts[idx] = "labels"
        return Path(*parts).with_suffix(".txt")
    return img_path.with_suffix(".txt")


def write_yolo_list_from_dataset(dataset: Any, out_path: Path, require_labels: bool = True) -> None:
    paths = get_image_paths_from_dataset(dataset)
    lines = []
    missing = 0
    for p in paths:
        p = Path(p)
        if require_labels:
            lbl = yolo_label_path(p)
            if not lbl.exists():
                missing += 1
                continue
        lines.append(str(p.resolve()))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""))
    if missing:
        print(f"[warn] list filtered missing labels: {missing}")


@register_dataset("SegListDataset")
class SegListDataset:
    def __init__(self, list_file: str, root: Optional[str] = None) -> None:
        self.list_file = Path(list_file)
        self.root = Path(root) if root else None
        self.items: List[tuple[Path, Optional[Path]]] = []

        if not self.list_file.exists():
            print(f"[warn] list_file not found: {self.list_file}")
            return

        for line in self.list_file.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            img = Path(parts[0])
            lbl = Path(parts[1]) if len(parts) > 1 else None
            if self.root is not None:
                if not img.is_absolute():
                    img = self.root / img
                if lbl is not None and not lbl.is_absolute():
                    lbl = self.root / lbl
            self.items.append((img, lbl))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        return self.items[index]

    def image_paths(self) -> List[Path]:
        return [p for p, _ in self.items]


@register_dataset("ImageFolderDataset")
class ImageFolderDataset:
    def __init__(self, root: str, recursive: bool = False) -> None:
        self.root = Path(root)
        self.recursive = recursive
        self.items: List[Path] = []

        if not self.root.exists():
            print(f"[warn] image folder not found: {self.root}")
            return

        pattern = "**/*" if recursive else "*"
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
        for p in sorted(self.root.glob(pattern)):
            if p.is_file() and p.suffix.lower() in exts:
                self.items.append(p)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        return self.items[index]

    def image_paths(self) -> List[Path]:
        return list(self.items)


@register_dataset("MultiDataset")
class MultiDataset:
    def __init__(self, dataset_list: Iterable[dict]) -> None:
        self.datasets = [build_dataset(cfg) for cfg in dataset_list]

    def __len__(self) -> int:
        return sum(len(d) for d in self.datasets)

    def __getitem__(self, index: int):
        for d in self.datasets:
            if index < len(d):
                return d[index]
            index -= len(d)
        raise IndexError(index)

    def image_paths(self) -> List[Path]:
        paths: List[Path] = []
        for d in self.datasets:
            paths.extend(get_image_paths_from_dataset(d))
        return paths


@register_dataloader("SimpleDataLoader")
class SimpleDataLoader:
    def __init__(
        self,
        dataset: Any,
        batch_size: int = 1,
        shuffle: bool = False,
        drop_last: bool = False,
    ) -> None:
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)

    def __iter__(self):
        idxs = list(range(len(self.dataset)))
        if self.shuffle:
            random.shuffle(idxs)
        batch = []
        for i in idxs:
            batch.append(self.dataset[i])
            if len(batch) >= self.batch_size:
                yield batch
                batch = []
        if batch and not self.drop_last:
            yield batch

    def __len__(self) -> int:
        n = len(self.dataset)
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size
