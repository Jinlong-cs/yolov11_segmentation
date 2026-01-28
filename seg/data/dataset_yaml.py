"""Ultralytics data.yaml generator."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable


def write_data_yaml(path: Path, dataset_dir: Path, class_names: Iterable[str]) -> None:
    path = Path(path)
    dataset_dir = Path(dataset_dir)
    names = list(class_names)
    lines = [
        f"path: {dataset_dir}",
        "train: images/train",
        "val: images/val",
        "",
        f"nc: {len(names)}",
        "names:",
    ]
    for idx, name in enumerate(names):
        lines.append(f"  {idx}: {name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def write_data_yaml_with_lists(path: Path, train_list: Path, val_list: Path, class_names: Iterable[str]) -> None:
    path = Path(path)
    names = list(class_names)
    lines = [
        f"train: {train_list}",
        f"val: {val_list}",
        "",
        f"nc: {len(names)}",
        "names:",
    ]
    for idx, name in enumerate(names):
        lines.append(f"  {idx}: {name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
