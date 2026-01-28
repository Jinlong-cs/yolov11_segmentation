"""Hardcoded W&B logging for training/validation curves and visuals."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import cv2
import numpy as np

from .pipeline.postprocess import union_from_ultralytics
from .pipeline.preprocess import TARGET_H, TARGET_W, letterbox_bgr, letterbox_mask
from .pipeline.vis import overlay_mask_bgr

def _maybe_init_wandb(wandb, wandb_cfg: Dict[str, Any]) -> None:
    if getattr(wandb, "run", None) is not None:
        return
    init_kwargs = {}
    if wandb_cfg.get("project"):
        init_kwargs["project"] = wandb_cfg["project"]
    if wandb_cfg.get("entity"):
        init_kwargs["entity"] = wandb_cfg["entity"]
    if wandb_cfg.get("name"):
        init_kwargs["name"] = wandb_cfg["name"]
    if wandb_cfg.get("tags"):
        init_kwargs["tags"] = wandb_cfg["tags"]
    wandb.init(**init_kwargs)


def _set_env(wandb_cfg: Dict[str, Any]) -> None:
    os.environ.setdefault("WANDB_MODE", wandb_cfg.get("mode", "online"))
    if wandb_cfg.get("project"):
        os.environ.setdefault("WANDB_PROJECT", wandb_cfg["project"])
    if wandb_cfg.get("entity"):
        os.environ.setdefault("WANDB_ENTITY", wandb_cfg["entity"])
    if wandb_cfg.get("name"):
        os.environ.setdefault("WANDB_NAME", wandb_cfg["name"])
    if wandb_cfg.get("tags"):
        tags = wandb_cfg["tags"]
        if isinstance(tags, (list, tuple)):
            tags = ",".join(tags)
        os.environ.setdefault("WANDB_TAGS", str(tags))


def _extract_metrics(obj: Any) -> Dict[str, float]:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return {k: float(v) for k, v in obj.items() if isinstance(v, (int, float))}
    if hasattr(obj, "results_dict"):
        return _extract_metrics(obj.results_dict)
    if hasattr(obj, "metrics"):
        return _extract_metrics(obj.metrics)
    if hasattr(obj, "__dict__"):
        return _extract_metrics(obj.__dict__)
    return {}


def _is_main_process(trainer: Any) -> bool:
    rank = getattr(trainer, "rank", 0)
    return rank in (0, -1)


def _get_global_step(trainer: Any) -> Optional[int]:
    step = getattr(trainer, "iter", None)
    if step is not None:
        try:
            return int(step)
        except Exception:
            return None
    epoch = getattr(trainer, "epoch", None)
    nb = getattr(trainer, "nb", None) or getattr(trainer, "num_batches", None)
    batch_i = getattr(trainer, "batch_i", None)
    if epoch is not None and nb is not None and batch_i is not None:
        try:
            return int(epoch * nb + batch_i + 1)
        except Exception:
            return None
    return None


def _to_float(val: Any) -> Optional[float]:
    try:
        if hasattr(val, "detach"):
            val = val.detach()
        if hasattr(val, "cpu"):
            val = val.cpu()
        return float(val)
    except Exception:
        return None


def _log_losses(wandb, trainer: Any, prefix: str, step: int) -> None:
    data = {"global_step": step}
    names = getattr(trainer, "loss_names", None)
    items = getattr(trainer, "loss_items", None)
    if names is not None and items is not None:
        try:
            for n, v in zip(names, items):
                fv = _to_float(v)
                if fv is not None:
                    data[f"{prefix}/{n}"] = fv
        except Exception:
            pass
    loss = getattr(trainer, "loss", None)
    if loss is not None:
        fv = _to_float(loss)
        if fv is not None:
            data[f"{prefix}/loss"] = fv
    if items is not None:
        try:
            total = float(np.array(items, dtype=np.float32).sum())
            data[f"{prefix}/total_loss"] = total
        except Exception:
            pass

    opt = getattr(trainer, "optimizer", None)
    if opt is not None:
        try:
            data[f"{prefix}/lr"] = float(opt.param_groups[0].get("lr", 0.0))
        except Exception:
            pass

    metrics = _extract_metrics(getattr(trainer, "metrics", None))
    for k, v in metrics.items():
        if "loss" in k:
            data[f"{prefix}/{k}"] = v

    if data:
        wandb.log(data, step=step)


def _log_images(wandb, paths: Iterable[Path], tag_prefix: str, step: int) -> None:
    images = []
    for p in paths:
        if p.exists():
            images.append(wandb.Image(str(p)))
    if images:
        wandb.log({"global_step": step, tag_prefix: images}, step=step)


def _force_train_mode(trainer: Any) -> None:
    try:
        import torch

        torch.set_grad_enabled(True)
    except Exception:
        pass
    try:
        trainer.model.train()
    except Exception:
        pass


def _load_list_file(list_path: Path, root: Optional[Path]) -> list[Path]:
    items: list[Path] = []
    if not list_path or not Path(list_path).exists():
        return items
    for line in Path(list_path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        img = Path(line.split()[0])
        if root and not img.is_absolute():
            img = root / img
        items.append(img)
    return items


def _collect_list_files(cfg: Any, split: str) -> list[Path]:
    loader = getattr(cfg, "data_loader" if split == "train" else "val_data_loader", None)
    if not loader or not isinstance(loader, dict):
        return []
    dataset_cfg = loader.get("dataset", {})
    if not isinstance(dataset_cfg, dict):
        return []
    dtype = dataset_cfg.get("type")
    if dtype == "SegListDataset":
        return [Path(dataset_cfg.get("list_file", ""))]
    if dtype == "MultiDataset":
        files = []
        for dcfg in dataset_cfg.get("dataset_list", []):
            if isinstance(dcfg, dict) and dcfg.get("list_file"):
                files.append(Path(dcfg["list_file"]))
        return files
    return []


def _select_vis_samples(cfg: Any, wandb_cfg: Dict[str, Any]) -> list[Path]:
    fixed = wandb_cfg.get("vis_fixed_list", [])
    if isinstance(fixed, (list, tuple)) and fixed:
        return [Path(p) for p in fixed]
    if isinstance(fixed, str) and fixed:
        p = Path(fixed)
        if p.exists():
            return _load_list_file(p, root=None)[: int(wandb_cfg.get("vis_num_samples", 5))]

    split = wandb_cfg.get("vis_split", "train")
    splits = ["train", "val"] if split == "both" else [split]
    paths: list[Path] = []
    for sp in splits:
        list_files = _collect_list_files(cfg, sp)
        for lf in list_files:
            root = lf.parent.parent if lf.parent.name == "lists" else lf.parent
            paths.extend(_load_list_file(lf, root=root))
    if not paths:
        return []

    num = int(wandb_cfg.get("vis_num_samples", 5))
    random.seed(0)
    return random.sample(paths, min(num, len(paths)))


def _get_vis_pool(cfg: Any, wandb_cfg: Dict[str, Any]) -> list[Path]:
    fixed = wandb_cfg.get("vis_fixed_list", [])
    if isinstance(fixed, (list, tuple)) and fixed:
        return [Path(p) for p in fixed]
    if isinstance(fixed, str) and fixed:
        p = Path(fixed)
        if p.exists():
            return _load_list_file(p, root=None)

    split = wandb_cfg.get("vis_split", "train")
    splits = ["train", "val"] if split == "both" else [split]
    paths: list[Path] = []
    for sp in splits:
        list_files = _collect_list_files(cfg, sp)
        for lf in list_files:
            root = lf.parent.parent if lf.parent.name == "lists" else lf.parent
            paths.extend(_load_list_file(lf, root=root))
    return paths


def _sample_vis_paths(
    pool: list[Path],
    num: int,
    strategy: str,
    rng: random.Random,
    state: dict[str, Any],
) -> list[Path]:
    if not pool or num <= 0:
        return []
    num = min(num, len(pool))
    if strategy == "round_robin":
        idx = int(state.get("rr_idx", 0))
        out = []
        for _ in range(num):
            out.append(pool[idx % len(pool)])
            idx += 1
        state["rr_idx"] = idx % len(pool)
        return out
    return rng.sample(pool, num)


def _mask_path_from_image(img_path: Path) -> Optional[Path]:
    parts = list(img_path.parts)
    if "images" in parts:
        idx = len(parts) - 1 - list(reversed(parts)).index("images")
        parts[idx] = "masks"
        return Path(*parts).with_suffix(".png")
    return None


def _build_vis_panel(
    image_bgr: np.ndarray,
    gt_mask_255: Optional[np.ndarray],
    pred_mask_255: Optional[np.ndarray],
    alpha: float,
) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    gt_mask = gt_mask_255 if gt_mask_255 is not None else np.zeros((h, w), dtype=np.uint8)
    pred_mask = pred_mask_255 if pred_mask_255 is not None else np.zeros((h, w), dtype=np.uint8)

    gt_mask_vis = cv2.cvtColor(gt_mask, cv2.COLOR_GRAY2BGR)
    pred_mask_vis = cv2.cvtColor(pred_mask, cv2.COLOR_GRAY2BGR)
    gt_overlay = overlay_mask_bgr(image_bgr, (gt_mask > 0).astype(np.uint8), alpha=alpha)
    pred_overlay = overlay_mask_bgr(image_bgr, (pred_mask > 0).astype(np.uint8), alpha=alpha)

    panel = np.concatenate([image_bgr, gt_mask_vis, pred_mask_vis, gt_overlay, pred_overlay], axis=1)
    return cv2.cvtColor(panel, cv2.COLOR_BGR2RGB)


def _build_vis_row(
    image_bgr: np.ndarray,
    gt_mask_255: Optional[np.ndarray],
    pred_mask_255: Optional[np.ndarray],
    target_size: tuple[int, int],
    alpha: float,
) -> np.ndarray:
    th, tw = target_size
    image_bgr = cv2.resize(image_bgr, (tw, th), interpolation=cv2.INTER_LINEAR)
    if gt_mask_255 is None:
        gt_mask_255 = np.zeros((th, tw), dtype=np.uint8)
    if pred_mask_255 is None:
        pred_mask_255 = np.zeros((th, tw), dtype=np.uint8)
    if gt_mask_255.shape[:2] != (th, tw):
        gt_mask_255 = cv2.resize(gt_mask_255, (tw, th), interpolation=cv2.INTER_NEAREST)
    if pred_mask_255.shape[:2] != (th, tw):
        pred_mask_255 = cv2.resize(pred_mask_255, (tw, th), interpolation=cv2.INTER_NEAREST)
    gt_vis = cv2.cvtColor(gt_mask_255, cv2.COLOR_GRAY2BGR)
    pred_vis = cv2.cvtColor(pred_mask_255, cv2.COLOR_GRAY2BGR)
    overlay_mask = pred_mask_255 if np.any(pred_mask_255) else gt_mask_255
    if np.any(overlay_mask):
        overlay = overlay_mask_bgr(image_bgr, (overlay_mask > 0).astype(np.uint8), alpha=alpha)
    else:
        overlay = image_bgr
    row = np.concatenate([image_bgr, gt_vis, pred_vis, overlay], axis=1)
    return cv2.cvtColor(row, cv2.COLOR_BGR2RGB)


def _get_val_loss(trainer: Any) -> Optional[float]:
    validator = getattr(trainer, "validator", None)
    for attr in ("loss", "loss_items"):
        loss_items = getattr(validator, attr, None)
        if loss_items is not None:
            try:
                return float(np.array(loss_items, dtype=np.float32).sum())
            except Exception:
                pass
    metrics = _extract_metrics(getattr(trainer, "metrics", None))
    for key in ("val/loss", "val/total_loss", "loss", "total_loss"):
        if key in metrics:
            return float(metrics[key])
    return None


def register_step_checkpoint_callbacks(
    model: Any,
    ckpt_cfg: Dict[str, Any],
    step_cfg: Optional[Dict[str, Any]] = None,
) -> None:
    if not ckpt_cfg or not ckpt_cfg.get("enabled", False):
        return
    if not hasattr(model, "add_callback"):
        print("[warn] model.add_callback not available; skip step checkpointing")
        return

    step_cfg = step_cfg or {}
    save_every = int(ckpt_cfg.get("save_every_n_steps", 0) or 0)
    if save_every <= 0:
        return
    save_dir_name = str(ckpt_cfg.get("save_dir_name", "steps_checkpoints"))
    save_last = bool(ckpt_cfg.get("save_last", True))
    save_best = bool(ckpt_cfg.get("save_best", True))
    save_to_weights_dir = bool(ckpt_cfg.get("save_to_weights_dir", False))
    weights_name_template = str(ckpt_cfg.get("weights_name_template", "float_{step}_iter.pth"))
    best_metric = str(ckpt_cfg.get("best_metric", "val/total_loss"))
    best_mode = str(ckpt_cfg.get("mode", ckpt_cfg.get("best_mode", "min"))).lower()
    best_value = float("inf") if best_mode == "min" else float("-inf")
    state = {"step": 0}

    def _get_ckpt_dir(trainer: Any) -> Path:
        return Path(getattr(trainer, "save_dir", ".")) / "checkpoints" / save_dir_name

    def _save_step_checkpoint(trainer: Any, step: int) -> None:
        if not _is_main_process(trainer):
            return
        _safe_save_model(trainer)
        weights_dir = Path(getattr(trainer, "save_dir", ".")) / "weights"
        src = weights_dir / "last.pt"
        dst_dir = _get_ckpt_dir(trainer)
        _copy_checkpoint_to_dir(src, dst_dir / f"step_{step}.pth")
        if save_last:
            _copy_checkpoint_to_dir(src, dst_dir / "last_checkpoint.pth")
        if save_to_weights_dir:
            try:
                name = weights_name_template.format(step=step)
            except Exception:
                name = f"float_{step}_iter.pth"
            _copy_checkpoint_to_dir(src, weights_dir / name)

    def on_train_batch_end(trainer):
        if not _is_main_process(trainer):
            return
        step = _get_global_step(trainer)
        if step is None or step <= state["step"]:
            step = state["step"] + 1
        state["step"] = step
        if save_every and step % save_every == 0:
            _save_step_checkpoint(trainer, step)

    def on_val_end(trainer):
        nonlocal best_value
        if not _is_main_process(trainer):
            return
        if not save_best:
            return
        metric_value = _get_metric_value(trainer, best_metric)
        if metric_value is None:
            return
        is_better = metric_value < best_value if best_mode == "min" else metric_value > best_value
        if not is_better:
            return
        best_value = metric_value
        _safe_save_model(trainer)
        weights_dir = Path(getattr(trainer, "save_dir", ".")) / "weights"
        src = weights_dir / "last.pt"
        dst_dir = _get_ckpt_dir(trainer)
        _copy_checkpoint_to_dir(src, dst_dir / "best_checkpoint.pth")

    def on_train_end(trainer):
        if not _is_main_process(trainer):
            return
        if not save_last:
            return
        _safe_save_model(trainer)
        weights_dir = Path(getattr(trainer, "save_dir", ".")) / "weights"
        src = weights_dir / "last.pt"
        dst_dir = _get_ckpt_dir(trainer)
        _copy_checkpoint_to_dir(src, dst_dir / "last_checkpoint.pth")

    model.add_callback("on_train_batch_end", on_train_batch_end)
    model.add_callback("on_val_end", on_val_end)
    model.add_callback("on_train_end", on_train_end)


def _copy_checkpoint(save_dir: Path, src_name: str, dst_name: str) -> None:
    src = save_dir / "weights" / src_name
    if not src.exists():
        return
    dst = save_dir / "weights" / dst_name
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(src.read_bytes())


def _copy_checkpoint_to_dir(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(src.read_bytes())
    return True


def _safe_save_model(trainer: Any) -> bool:
    save_model = getattr(trainer, "save_model", None)
    if not callable(save_model):
        return False
    prev_fitness = getattr(trainer, "fitness", None)
    try:
        if hasattr(trainer, "fitness"):
            trainer.fitness = float("-inf")
        save_model()
        return True
    except Exception:
        return False
    finally:
        if hasattr(trainer, "fitness"):
            trainer.fitness = prev_fitness


def _get_metric_value(trainer: Any, key: str) -> Optional[float]:
    if key in ("val/total_loss", "val/loss"):
        return _get_val_loss(trainer)
    metrics = _extract_metrics(getattr(trainer, "metrics", None))
    if key in metrics:
        return float(metrics[key])
    return None


def register_wandb_callbacks(
    model: Any,
    wandb_cfg: Dict[str, Any],
    step_cfg: Optional[Dict[str, Any]] = None,
    cfg: Optional[Any] = None,
) -> Optional[Any]:
    if not wandb_cfg or not wandb_cfg.get("enabled", False):
        return None
    try:
        import wandb
        from wandb.integration.ultralytics import add_wandb_callback
    except Exception as e:
        print(f"[warn] wandb not available: {e}")
        return None

    _set_env(wandb_cfg)
    try:
        add_wandb_callback(model, enable_model_checkpointing=bool(wandb_cfg.get("log_model", False)))
    except Exception as e:
        print(f"[warn] wandb ultralytics callback failed: {e}")
    _maybe_init_wandb(wandb, wandb_cfg)
    try:
        wandb.define_metric("global_step")
        wandb.define_metric("train/*", step_metric="global_step")
        wandb.define_metric("val/*", step_metric="global_step")
        wandb.define_metric("train/vis_panel", step_metric="global_step")
    except Exception:
        pass

    if not hasattr(model, "add_callback"):
        print("[warn] model.add_callback not available; skip extra W&B visuals")
        return wandb

    step_cfg = step_cfg or {}
    max_steps = step_cfg.get("max_steps")
    log_every = int(step_cfg.get("log_every_n_steps") or 50)
    val_every = step_cfg.get("val_every_n_steps")
    val_every = int(val_every) if val_every else None

    vis_every = int(wandb_cfg.get("vis_every_n_steps", 500))
    vis_alpha = float(wandb_cfg.get("vis_alpha", 0.45))
    vis_pool: list[Path] = []
    vis_state: dict[str, Any] = {}
    vis_seed = wandb_cfg.get("vis_seed", None)
    vis_rng = random.Random(vis_seed)
    vis_strategy = str(wandb_cfg.get("vis_sampling", "random")).lower()
    vis_num = int(wandb_cfg.get("vis_num_samples", 5))
    vis_shuffle = bool(wandb_cfg.get("vis_shuffle", vis_strategy == "round_robin"))
    best_state = {"best_loss": float("inf")}
    state = {"step": 0}
    vis_model_cache = {"model": None, "ckpt": None, "mtime": None}
    vis_warned_no_ckpt = False
    vis_warned_load_fail = False

    def _get_vis_model(trainer) -> Optional[Any]:
        nonlocal vis_warned_no_ckpt, vis_warned_load_fail
        ckpt = Path(getattr(trainer, "save_dir", ".")) / "weights" / "last.pt"
        if not ckpt.exists():
            if not vis_warned_no_ckpt:
                print("[warn] W&B visuals: skip predictions until checkpoint exists.")
                vis_warned_no_ckpt = True
            return None
        try:
            mtime = ckpt.stat().st_mtime
        except OSError:
            return None
        if (
            vis_model_cache["model"] is None
            or vis_model_cache["ckpt"] != ckpt
            or vis_model_cache["mtime"] != mtime
        ):
            try:
                from ultralytics import YOLO

                vis_model_cache["model"] = YOLO(str(ckpt))
                vis_model_cache["ckpt"] = ckpt
                vis_model_cache["mtime"] = mtime
            except Exception as e:
                if not vis_warned_load_fail:
                    print(f"[warn] W&B visuals: failed to load {ckpt}: {e}")
                    vis_warned_load_fail = True
                vis_model_cache["model"] = None
        return vis_model_cache["model"]

    def _run_validation(trainer, step: int) -> None:
        import torch

        if not hasattr(trainer, "validator") and not hasattr(trainer, "validate"):
            print("[warn] trainer has no validator; skip step-based val")
            return
        if getattr(trainer, "_wandb_in_val", False):
            return
        trainer._wandb_in_val = True
        try:
            if callable(getattr(trainer, "validator", None)):
                try:
                    trainer.validator(trainer)
                except TypeError:
                    trainer.validator()
            elif callable(getattr(trainer, "validate", None)):
                trainer.validate()
            else:
                print("[warn] validator not callable; skip step-based val")
        except Exception as e:
            print(f"[warn] step-based val failed: {e}")
        finally:
            trainer._wandb_in_val = False
            setattr(trainer, "_wandb_val_step", step)
            _force_train_mode(trainer)

    def _log_visuals(trainer, step: int) -> None:
        nonlocal vis_pool
        if cfg is None:
            return
        preprocess_cfg = getattr(cfg, "preprocess", {}) if cfg else {}
        if not vis_pool:
            vis_pool = _get_vis_pool(cfg, wandb_cfg)
            if vis_shuffle and vis_pool:
                vis_rng.shuffle(vis_pool)
        if not vis_pool:
            return
        vis_samples = _sample_vis_paths(vis_pool, vis_num, vis_strategy, vis_rng, vis_state)
        if not vis_samples:
            return

        vis_model = _get_vis_model(trainer)
        rows = []
        post_cfg = getattr(cfg, "postprocess", {}) if cfg else {}
        thr = float(post_cfg.get("mask_thr", 0.5))
        keep_largest = bool(post_cfg.get("keep_largest_only", False))
        min_area = int(post_cfg.get("min_area", 0))

        device = getattr(trainer, "device", None) or getattr(cfg, "device", None)
        predict_cfg = getattr(cfg, "predict", {}) if cfg else {}
        conf = float(predict_cfg.get("conf", 0.25))
        iou = float(predict_cfg.get("iou", 0.7))
        for img_path in vis_samples:
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                continue
            bgr_lb, meta = letterbox_bgr(bgr, preprocess_cfg)
            gt_mask = None
            mask_path = _mask_path_from_image(img_path)
            if mask_path and mask_path.exists():
                gt_mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
                if gt_mask is not None and gt_mask.ndim == 3:
                    gt_mask = gt_mask[:, :, 0]
            try:
                if vis_model is None:
                    pred_mask = None
                else:
                    results = vis_model.predict(
                        source=str(img_path),
                        imgsz=(TARGET_H, TARGET_W),
                        conf=conf,
                        iou=iou,
                        device=device,
                        verbose=False,
                    )
                    res0 = results[0] if results else None
                    pred_mask01_orig = union_from_ultralytics(
                        res0,
                        thr=thr,
                        letterbox_meta=meta,
                        keep_largest_only=keep_largest,
                        min_area=min_area,
                    )
                    pred_mask = (pred_mask01_orig * 255).astype(np.uint8)
            except Exception as e:
                print(f"[warn] predict failed for {img_path}: {e}")
                pred_mask = None

            gt_mask_lb = letterbox_mask(gt_mask, meta) if gt_mask is not None else None
            pred_mask_lb = letterbox_mask(pred_mask, meta) if pred_mask is not None else None
            row = _build_vis_row(
                bgr_lb,
                gt_mask_lb,
                pred_mask_lb,
                target_size=(TARGET_H, TARGET_W),
                alpha=vis_alpha,
            )
            rows.append(row)

        if rows:
            grid = np.concatenate(rows, axis=0)
            wandb.log({"global_step": step, "train/vis_panel": wandb.Image(grid)}, step=step)
        _force_train_mode(trainer)

    def on_train_batch_start(trainer):
        if not _is_main_process(trainer):
            return
        _force_train_mode(trainer)

    def on_train_batch_end(trainer):
        if not _is_main_process(trainer):
            return
        step = _get_global_step(trainer)
        if step is None or step <= state["step"]:
            step = state["step"] + 1
        state["step"] = step
        if max_steps is not None and step >= int(max_steps):
            try:
                trainer.stop = True
            except Exception:
                pass
        if log_every and step % log_every == 0:
            print(f"[step] {step}", flush=True)
            _log_losses(wandb, trainer, prefix="train", step=step)
        if val_every and step % val_every == 0:
            _run_validation(trainer, step)
        if vis_every and step % vis_every == 0:
            _log_visuals(trainer, step)

    def on_val_end(trainer):
        if not _is_main_process(trainer):
            return
        step = getattr(trainer, "_wandb_val_step", None) or _get_global_step(trainer) or state["step"]
        _log_losses(wandb, trainer, prefix="val", step=step)
        val_loss = _get_val_loss(trainer)
        if val_loss is not None:
            wandb.log({"global_step": step, "val/total_loss": val_loss}, step=step)
        if val_loss is not None and val_loss < best_state["best_loss"]:
            best_state["best_loss"] = val_loss
            save_dir = Path(getattr(trainer, "save_dir", "."))
            _copy_checkpoint(save_dir, "last.pt", "best.pth")

    def on_train_end(trainer):
        if not _is_main_process(trainer):
            return
        save_dir = Path(getattr(trainer, "save_dir", "."))
        _copy_checkpoint(save_dir, "last.pt", "last.pth")

    model.add_callback("on_train_batch_start", on_train_batch_start)
    model.add_callback("on_train_batch_end", on_train_batch_end)
    model.add_callback("on_val_end", on_val_end)
    model.add_callback("on_train_end", on_train_end)
    return wandb
