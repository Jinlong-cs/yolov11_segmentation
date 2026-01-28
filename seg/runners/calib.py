"""Calibration data saver."""

from __future__ import annotations

import json
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from ..data.dataloader import build_dataloader, get_image_paths_from_dataset
from ..pipeline.preprocess import TARGET_H, TARGET_W, bgr_to_nv12_flat, letterbox_bgr, preprocess_fixed_640x352
from ..registry import register


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def _iter_images(src: Path) -> List[Path]:
    if src.is_file() and src.suffix.lower() in IMG_EXTS:
        return [src]
    return [p for p in sorted(src.rglob("*")) if p.is_file() and p.suffix.lower() in IMG_EXTS]


def _read_list_file(list_file: Path, root: Optional[Path]) -> List[Path]:
    if not list_file.exists():
        print(f"[warn] list_file not found: {list_file}")
        return []
    paths: List[Path] = []
    for line in list_file.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        p = Path(parts[0])
        if root is not None and not p.is_absolute():
            p = root / p
        paths.append(p)
    return paths


def _make_out_stem(p: Path, root: Optional[Path]) -> str:
    if root is not None:
        try:
            rel = p.relative_to(root)
            return rel.as_posix().rsplit(".", 1)[0].replace("/", "_")
        except Exception:
            pass
    return p.stem


def _jsonify(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, tuple):
        return [_jsonify(v) for v in obj]
    if isinstance(obj, list):
        return [_jsonify(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _jsonify(v) for k, v in obj.items()}
    return obj


@register("SaveCalibDataRunner")
class SaveCalibDataRunner:
    def __init__(self, runner_cfg, cfg) -> None:
        self.runner_cfg = runner_cfg
        self.cfg = cfg

    def run(self) -> None:
        calib_cfg = dict(self.runner_cfg.get("calib", {}))
        images_dir = Path(calib_cfg.get("images_dir", ""))
        data_dir = Path(calib_cfg.get("data_dir", calib_cfg.get("out_dir", "runs/calib")))
        meta_dir_cfg = calib_cfg.get("meta_dir")
        meta_dir = Path(meta_dir_cfg) if meta_dir_cfg else data_dir
        data_dir.mkdir(parents=True, exist_ok=True)

        sample_num = int(calib_cfg.get("sample_num", 100))
        seed = int(calib_cfg.get("seed", 0))
        preprocess_cfg = calib_cfg.get("preprocess") or getattr(self.cfg, "preprocess", {})
        out_format = str(calib_cfg.get("out_format", "bin")).lower()
        dtype = str(calib_cfg.get("dtype", "float32")).lower()
        layout = str(calib_cfg.get("layout", "NCHW")).upper()
        write_list = bool(calib_cfg.get("write_list", True))
        write_meta = bool(calib_cfg.get("write_meta", True))
        list_name = str(calib_cfg.get("list_name", "list.txt"))
        list_full_path = bool(calib_cfg.get("list_full_path", False))
        preview_count = int(calib_cfg.get("preview_count", 0))
        if (write_list or write_meta) and meta_dir != data_dir:
            meta_dir.mkdir(parents=True, exist_ok=True)

        list_file = calib_cfg.get("list_file")
        list_root = calib_cfg.get("list_root")
        root_path = Path(list_root) if list_root else (images_dir if images_dir.exists() else None)

        loader_cfg = calib_cfg.get("data_loader") or getattr(self.cfg, "data_loader", None)
        if list_file:
            files = _read_list_file(Path(list_file), root_path)
        elif loader_cfg:
            loader = build_dataloader(loader_cfg)
            dataset = getattr(loader, "dataset", loader)
            files = get_image_paths_from_dataset(dataset)
        else:
            files = _iter_images(images_dir)
        if not files:
            print(f"[warn] no images under: {images_dir}")
            return

        random.seed(seed)
        random.shuffle(files)
        files = files[: min(sample_num, len(files))]

        names: List[str] = []
        records: List[Dict[str, Any]] = []
        preview_dir = meta_dir / "preview"
        for p in files:
            bgr = cv2.imread(str(p))
            if bgr is None:
                print(f"[warn] cannot read: {p}")
                continue
            out_stem = _make_out_stem(p, root_path)

            if out_format == "nv12":
                if dtype != "uint8":
                    raise ValueError("nv12 out_format requires dtype=uint8")
                lb_bgr, meta = letterbox_bgr(bgr, preprocess_cfg)
                nv12 = bgr_to_nv12_flat(lb_bgr)
                expected = TARGET_H * TARGET_W * 3 // 2
                assert nv12.size == expected, f"nv12 size mismatch: {nv12.size} vs {expected}"
                out_name = f"{out_stem}.nv12"
                out_path = data_dir / out_name
                nv12.tofile(str(out_path))
                names.append(out_name)
                records.append(
                    {
                        "file": out_name,
                        "source": str(p),
                        "meta": asdict(meta),
                    }
                )
                continue

            x, meta = preprocess_fixed_640x352(bgr, preprocess_cfg)
            if x.shape != (1, 3, TARGET_H, TARGET_W):
                raise ValueError(f"preprocess shape mismatch: {x.shape}, expect (1,3,{TARGET_H},{TARGET_W})")

            if layout == "NHWC":
                x = np.transpose(x, (0, 2, 3, 1))

            if out_format == "rgb" and preprocess_cfg.get("normalize") == "0_1":
                x = x * 255.0

            if dtype == "uint8":
                x = np.clip(x * 255.0, 0, 255).astype(np.uint8)
            elif dtype == "int8":
                x = np.clip(x * 255.0, 0, 255).astype(np.int8)
            else:
                x = x.astype(np.float32)

            ext = ".bin" if out_format == "bin" else ".rgb"
            out_name = f"{out_stem}{ext}"
            out_path = data_dir / out_name
            x.tofile(str(out_path))
            names.append(out_name)
            records.append(
                {
                    "file": out_name,
                    "source": str(p),
                    "meta": asdict(meta),
                }
            )

            if preview_count > 0 and len(names) <= preview_count:
                preview_dir.mkdir(parents=True, exist_ok=True)
                if layout == "NHWC":
                    rgb = x[0]
                else:
                    rgb = np.transpose(x[0], (1, 2, 0))
                if rgb.dtype != np.uint8:
                    rgb = np.clip(rgb, 0.0, 255.0).astype(np.uint8)
                bgr_preview = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(preview_dir / f"{out_stem}_preview.png"), bgr_preview)

        if write_list:
            list_path = meta_dir / list_name
            if list_full_path:
                lines = [str(data_dir / n) for n in names]
            else:
                lines = names
            list_path.write_text("\n".join(lines) + "\n")

        if write_meta:
            meta_path = meta_dir / "meta.json"
            meta_payload = {
                "dtype": dtype,
                "layout": layout,
                "out_format": out_format,
                "data_dir": str(data_dir),
                "preprocess": _jsonify(preprocess_cfg),
                "records": records,
            }
            meta_path.write_text(json.dumps(meta_payload, indent=2, ensure_ascii=True) + "\n")

        print(f"[done] wrote {len(names)} files to {data_dir}")
        if meta_dir != data_dir and (write_list or write_meta):
            print(f"[done] metadata -> {meta_dir}")
