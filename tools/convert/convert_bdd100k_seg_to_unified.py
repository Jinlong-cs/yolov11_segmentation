#!/usr/bin/env python3
"""Convert BDD100K segmentation dataset into unified format + list files."""

from __future__ import annotations

import argparse
import os
import random
import shutil
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from seg.data.mask2label import mask_to_yolo_lines, write_yolo_label  # noqa: E402

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
LBL_EXTS = {".png"}
POSITIVE_IDS = (1, 2)
BDD_TRAIN_ID_ROAD = 0
BDD_LABEL_ID_ROAD = 7


def normalize_label_stem(stem: str) -> str:
    for suffix in ("_train_id", "_val_id", "_id"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def build_label_map(labels_dir: Path) -> Dict[str, Path]:
    mp: Dict[str, Path] = {}
    for p in labels_dir.iterdir():
        if not p.is_file() or p.suffix.lower() not in LBL_EXTS:
            continue
        mp[normalize_label_stem(p.stem)] = p
    return mp


def iter_images(images_dir: Path) -> List[Path]:
    ims: List[Path] = []
    for ext in IMG_EXTS:
        ims.extend(images_dir.glob(f"*{ext}"))
    return sorted(ims)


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


def _infer_label_mode(label_path: Path, lab: np.ndarray) -> str:
    uniq = np.unique(lab)
    uniq_set = set(uniq.tolist())
    if uniq_set.issubset({0, 1, 2}):
        return "drivable"
    train_id_set = set(range(20)) | {255}
    if uniq_set.issubset(train_id_set):
        return "train_id"
    stem = label_path.stem
    if "_train_id" in stem:
        return "train_id"
    if stem.endswith("_id"):
        return "label_id"
    if lab.max() <= 20:
        return "train_id"
    return "label_id"


def load_bdd_drivable_mask(label_path: Path, positive_ids: Iterable[int], label_mode: str) -> np.ndarray:
    lab = cv2.imread(str(label_path), cv2.IMREAD_UNCHANGED)
    if lab is None:
        raise RuntimeError(f"Failed to read label: {label_path}")
    if lab.ndim == 3:
        lab = lab[:, :, 0]
    if label_mode == "auto":
        label_mode = _infer_label_mode(label_path, lab)
    if label_mode == "drivable":
        mask01 = np.isin(lab, list(positive_ids)).astype(np.uint8)
    elif label_mode == "train_id":
        mask01 = (lab == BDD_TRAIN_ID_ROAD).astype(np.uint8)
    elif label_mode == "label_id":
        mask01 = (lab == BDD_LABEL_ID_ROAD).astype(np.uint8)
    else:
        raise ValueError(f"Unknown label_mode: {label_mode}")
    mask255 = mask01 * 255
    return mask255


def validate_binary_mask(mask_255: np.ndarray, tag: str, debug: bool) -> None:
    assert mask_255.dtype == np.uint8, f"{tag} mask dtype must be uint8"
    uniq = np.unique(mask_255)
    assert set(uniq.tolist()).issubset({0, 255}), f"{tag} binary mask must be {{0,255}}, got {uniq}"
    if debug:
        print(f"[debug] {tag} mask dtype={mask_255.dtype} min={mask_255.min()} max={mask_255.max()} uniq={uniq}")


def resolve_seg_root(src_root: Path) -> Path:
    if (src_root / "images").exists() and (src_root / "labels").exists():
        return src_root
    candidate = src_root / "bdd100k_seg" / "bdd100k" / "seg"
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Cannot locate seg root under: {src_root}")


def choose_label_dir(seg_root: Path, mask_dir: str) -> Tuple[str, Path]:
    if mask_dir == "auto":
        labels = seg_root / "labels"
        color_labels = seg_root / "color_labels"
        if labels.exists():
            return "labels", labels
        if color_labels.exists():
            print("[warn] using color_labels (no id conversion applied)")
            return "color_labels", color_labels
        raise FileNotFoundError("Neither labels/ nor color_labels/ exists under seg root")
    cand = seg_root / mask_dir
    if not cand.exists():
        raise FileNotFoundError(f"Mask dir not found: {cand}")
    return mask_dir, cand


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
    ap.add_argument("--src_root", type=Path, default="../datasets_ori/BDD100K/" , help="BDD100K root (contains bdd100k_seg/bdd100k/seg)")
    ap.add_argument("--out_root", type=Path, default="./datasets/", help="Output root for unified dataset")
    ap.add_argument("--mask_dir", choices=["labels", "color_labels", "auto"], default="labels")
    ap.add_argument("--min_area", type=int, default=200)
    ap.add_argument("--approx_eps_ratio", type=float, default=0.002)
    ap.add_argument("--keep_largest_only", action="store_true", default=False)
    ap.add_argument("--class_id", type=int, default=0)
    ap.add_argument("--label_mode", choices=["auto", "drivable", "train_id", "label_id"], default="auto")
    ap.add_argument("--link_type", choices=["symlink", "hardlink", "copy"], default="copy")
    ap.add_argument("--path_mode", choices=["abs", "rel"], default="abs")
    ap.add_argument("--list_root", type=Path, default=DEFAULT_LIST_ROOT, help="Override list path root")
    ap.add_argument("--strict", action="store_true", help="Fail if any missing pairs")
    ap.add_argument("--dump_vis", type=int, default=-1, help="Randomly dump N overlays for sanity check (-1 for all)")
    ap.add_argument("--debug_mask", action="store_true", default=False)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    seg_root = resolve_seg_root(args.src_root)
    mask_dir_name, mask_root = choose_label_dir(seg_root, args.mask_dir)
    if mask_dir_name == "color_labels":
        raise RuntimeError("BDD100K color_labels not supported for drivable ids; use labels/ (id mask)")

    dataset_name = "BDD100K"
    out_ds = args.out_root / dataset_name
    out_images = out_ds / "images"
    out_labels = out_ds / "labels"
    out_masks = out_ds / "masks"
    out_vis = out_ds / "vis"

    stats = {}
    list_paths = {}

    random.seed(args.seed)

    list_dir = out_ds / "lists"
    for split in ("train", "val"):
        images_dir = seg_root / "images" / split
        labels_dir = mask_root / split
        if not images_dir.exists() or not labels_dir.exists():
            raise FileNotFoundError(f"Missing split dir: {images_dir} or {labels_dir}")

        label_map = build_label_map(labels_dir)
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
            label_path = label_map.get(img_path.stem)
            if label_path is None or not label_path.exists():
                missing += 1
                if args.strict:
                    raise RuntimeError(f"Missing label for: {img_path}")
                continue

            out_img = out_img_dir / img_path.name
            out_lbl = out_lbl_dir / f"{img_path.stem}.txt"
            out_mask = out_masks / split / f"{img_path.stem}.png"

            ensure_link(img_path, out_img, args.link_type)
            try:
                mask255 = load_bdd_drivable_mask(label_path, POSITIVE_IDS, args.label_mode)
            except Exception as e:
                missing += 1
                if args.strict:
                    raise
                print(f"[warn] {e}")
                continue
            validate_binary_mask(mask255, "bdd100k", args.debug_mask)
            out_mask.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_mask), mask255)

            lines_yolo = mask_to_yolo_lines(
                (mask255 > 0).astype(np.uint8),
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

        stats[split] = {"kept": kept, "missing": missing}
        list_paths[split] = list_path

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
                validate_binary_mask(mask, "bdd100k", args.debug_mask)
                ov = overlay_mask(bgr, mask)
                cv2.imwrite(str(out_vis_dir / f"{img_p.stem}_overlay.jpg"), ov)

        print(f"[{split}] kept={kept}, missing={missing}, list={list_path}")

    print("[done] output root:", out_ds)
    print("[list_root]", args.list_root)
    print("[mask_dir]", mask_dir_name, "class_id=", args.class_id, "label_mode=", args.label_mode)


if __name__ == "__main__":
    main()
