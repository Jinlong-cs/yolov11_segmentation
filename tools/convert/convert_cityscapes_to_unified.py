#!/usr/bin/env python3
"""Convert Cityscapes into unified format + list files."""

from __future__ import annotations

import argparse
import os
import random
import shutil
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from seg.data.mask2label import mask_to_yolo_lines, write_yolo_label  # noqa: E402

IMG_EXTS = {".png"}


def get_road_id(mask_type: str) -> int:
    if mask_type == "labelIds":
        return 7
    if mask_type == "labelTrainIds":
        return 0
    raise ValueError(f"Unknown mask_type: {mask_type}")


def resolve_cityscapes_root(src_root: Path) -> Path:
    if (src_root / "leftImg8bit").exists() and (src_root / "gtFine").exists():
        return src_root
    raise FileNotFoundError(f"Cannot locate Cityscapes root under: {src_root}")


def iter_images(images_dir: Path) -> List[Path]:
    return sorted([p for p in images_dir.rglob("*.png") if p.is_file()])


def label_path_for_image(img_path: Path, gtfine_root: Path, split: str, mask_type: str) -> Path:
    suffix = "labelIds" if mask_type == "labelIds" else "labelTrainIds"
    name = img_path.name.replace("_leftImg8bit", f"_gtFine_{suffix}")
    return gtfine_root / split / img_path.parent.name / name


def ensure_link(src: Path, dst: Path, link_type: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    if link_type == "symlink":
        os.symlink(src.resolve(), dst)
    elif link_type == "hardlink":
        os.link(src, dst)
    elif link_type == "copy":
        shutil.copy2(src, dst)
    else:
        raise ValueError(f"Unknown link_type: {link_type}")


def overlay_mask(image_bgr: np.ndarray, mask_255: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    out = image_bgr.copy()
    if mask_255.ndim == 3:
        mask_255 = mask_255[:, :, 0]
    mask_bool = mask_255.astype(np.uint8) == 255
    green = np.zeros_like(out, dtype=np.uint8)
    green[:, :, 1] = 255
    out[mask_bool] = (out[mask_bool].astype(np.float32) * (1 - alpha) + green[mask_bool].astype(np.float32) * alpha).astype(np.uint8)
    return out


def load_mask01(label_path: Path, road_id: int) -> np.ndarray:
    lab = cv2.imread(str(label_path), cv2.IMREAD_UNCHANGED)
    if lab is None:
        raise RuntimeError(f"Failed to read label: {label_path}")
    if lab.ndim == 3:
        lab = lab[:, :, 0]
    return (lab == road_id).astype(np.uint8)


def mask01_to_255(mask01: np.ndarray) -> np.ndarray:
    return (mask01 > 0).astype(np.uint8) * 255


def validate_binary_mask(mask_255: np.ndarray, tag: str, debug: bool) -> None:
    assert mask_255.dtype == np.uint8, f"{tag} mask dtype must be uint8"
    uniq = np.unique(mask_255)
    assert set(uniq.tolist()).issubset({0, 255}), f"{tag} binary mask must be {{0,255}}, got {uniq}"
    if debug:
        print(f"[debug] {tag} mask dtype={mask_255.dtype} min={mask_255.min()} max={mask_255.max()} uniq={uniq}")


def write_list(lines: List[str], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""))


def format_path(p: Path, mode: str, root: Path) -> str:
    if mode == "abs":
        return str(p.absolute())
    if mode == "rel":
        return str(p.relative_to(root))
    raise ValueError(f"Unknown path_mode: {mode}")


def format_list_path(p: Path, mode: str, root: Path, list_root: Optional[Path], dataset_name: str) -> str:
    if list_root is not None:
        rel = p.relative_to(root)
        return str((list_root / dataset_name / rel).as_posix())
    return format_path(p, mode, root)


DEFAULT_LIST_ROOT = Path("/mnt/sznas/yzf/Segmentation")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src_root", type=Path, default="../datasets_ori/CityScapes/" , help="Cityscapes root (contains leftImg8bit/ and gtFine/)")
    ap.add_argument("--out_root", type=Path, default="./datasets/", help="Output root for unified dataset")
    ap.add_argument("--mask_type", choices=["labelIds", "labelTrainIds"], default="labelIds")
    ap.add_argument("--min_area", type=int, default=200)
    ap.add_argument("--approx_eps_ratio", type=float, default=0.002)
    ap.add_argument("--keep_largest_only", action="store_true", default=False)
    ap.add_argument("--class_id", type=int, default=0)
    ap.add_argument("--link_type", choices=["symlink", "hardlink", "copy"], default="copy")
    ap.add_argument("--path_mode", choices=["abs", "rel"], default="abs")
    ap.add_argument("--list_root", type=Path, default=DEFAULT_LIST_ROOT, help="Override list path root")
    ap.add_argument("--strict", action="store_true", help="Fail if any missing pairs")
    ap.add_argument("--dump_vis", type=int, default=-1, help="Randomly dump N overlays for sanity check (-1 for all)")
    ap.add_argument("--debug_mask", action="store_true", default=False)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    root = resolve_cityscapes_root(args.src_root)
    left_root = root / "leftImg8bit"
    gt_root = root / "gtFine"
    road_id = get_road_id(args.mask_type)

    dataset_name = "Cityscapes"
    out_ds = args.out_root / dataset_name
    out_images = out_ds / "images"
    out_labels = out_ds / "labels"
    out_masks = out_ds / "masks"
    out_vis = out_ds / "vis"

    random.seed(args.seed)

    list_dir = out_ds / "lists"
    for split in ("train", "val"):
        images_dir = left_root / split
        labels_dir = gt_root / split
        if not images_dir.exists() or not labels_dir.exists():
            raise FileNotFoundError(f"Missing split dir: {images_dir} or {labels_dir}")

        images = iter_images(images_dir)
        if not images:
            print(f"[warn] no images in: {images_dir}")

        out_img_dir = out_images / split
        out_lbl_dir = out_labels / split

        missing = 0
        kept = 0
        lines: List[str] = []
        pairs: List[Tuple[Path, Path]] = []

        for img_path in images:
            label_path = label_path_for_image(img_path, gt_root, split, args.mask_type)
            if not label_path.exists():
                missing += 1
                if args.strict:
                    raise RuntimeError(f"Missing label for: {img_path}")
                continue

            rel = img_path.relative_to(images_dir)
            out_img = out_img_dir / rel
            out_lbl = out_lbl_dir / rel.parent / f"{img_path.stem}.txt"
            out_mask = out_masks / split / rel.parent / f"{img_path.stem}.png"

            ensure_link(img_path, out_img, args.link_type)
            out_lbl.parent.mkdir(parents=True, exist_ok=True)
            try:
                mask01 = load_mask01(label_path, road_id)
            except Exception as e:
                missing += 1
                if args.strict:
                    raise
                print(f"[warn] {e}")
                continue

            out_mask.parent.mkdir(parents=True, exist_ok=True)
            mask255 = mask01_to_255(mask01)
            validate_binary_mask(mask255, "cityscapes", args.debug_mask)
            cv2.imwrite(str(out_mask), mask255)

            lines_yolo = mask_to_yolo_lines(
                mask01,
                min_area=args.min_area,
                approx_eps_ratio=args.approx_eps_ratio,
                keep_largest_only=args.keep_largest_only,
                cls_id=args.class_id,
            )
            write_yolo_label(out_lbl, lines_yolo)

            lines.append(f"{format_list_path(out_img, args.path_mode, out_ds, args.list_root, dataset_name)}")
            pairs.append((out_img, out_mask))
            kept += 1

        list_path = list_dir / f"{split}.txt"
        write_list(lines, list_path)

        if args.dump_vis != 0 and pairs:
            if args.dump_vis < 0:
                sample = pairs
            else:
                sample = random.sample(pairs, min(args.dump_vis, len(pairs)))
            out_vis_dir = out_vis / split
            out_vis_dir.mkdir(parents=True, exist_ok=True)
            for img_p, mask_p in sample:
                bgr = cv2.imread(str(img_p))
                mask = cv2.imread(str(mask_p), cv2.IMREAD_UNCHANGED)
                if bgr is None or mask is None:
                    continue
                validate_binary_mask(mask, "cityscapes", args.debug_mask)
                ov = overlay_mask(bgr, mask)
                cv2.imwrite(str(out_vis_dir / f"{img_p.stem}_overlay.jpg"), ov)

        print(f"[{split}] kept={kept}, missing={missing}, list={list_path}")

    print("[done] output root:", out_ds)
    print("[list_root]", args.list_root)
    print("[mask_type]", args.mask_type, "road_id=", road_id, "class_id=", args.class_id)


if __name__ == "__main__":
    main()
