"""Ultralytics training runner."""

from __future__ import annotations

import math
from pathlib import Path

from ultralytics import YOLO

from ..data.dataloader import build_dataloader, write_yolo_list_from_dataset
from ..data.dataset_yaml import write_data_yaml_with_lists
from ..pipeline.preprocess import TARGET_H, TARGET_W
from ..registry import register
from ..wandb_logger import register_step_checkpoint_callbacks, register_wandb_callbacks


@register("UltralyticsTrainRunner")
class UltralyticsTrainRunner:
    def __init__(self, runner_cfg, cfg) -> None:
        self.runner_cfg = runner_cfg
        self.cfg = cfg

    def run(self) -> None:
        ultra_cfg = self.runner_cfg.get("ultra", {})
        train_cfg = dict(self.runner_cfg.get("train", {}))
        wandb_cfg = self.runner_cfg.get("wandb", {})
        ckpt_cfg = self.runner_cfg.get("step_checkpoint", {})

        max_steps = train_cfg.pop("max_steps", None)
        log_every = train_cfg.pop("log_every_n_steps", None)
        val_every = train_cfg.pop("val_every_n_steps", None)
        num_gpus = train_cfg.pop("num_gpus", None)

        if num_gpus is not None and "device" not in train_cfg:
            num_gpus = int(num_gpus)
            if num_gpus > 0:
                train_cfg["device"] = ",".join(str(i) for i in range(num_gpus))

        model_path = ultra_cfg.get("model", "yolo11n-seg.pt")
        model = YOLO(model_path)

        step_cfg = {
            "max_steps": max_steps,
            "log_every_n_steps": log_every,
            "val_every_n_steps": val_every,
        }
        register_step_checkpoint_callbacks(model, ckpt_cfg, step_cfg=step_cfg)
        register_wandb_callbacks(model, wandb_cfg, step_cfg=step_cfg, cfg=self.cfg)

        if "data" not in train_cfg and hasattr(self.cfg, "canonical"):
            train_cfg["data"] = str(self.cfg.canonical.get("data_yaml_path"))
        if "imgsz" not in train_cfg and hasattr(self.cfg, "imgsz"):
            train_cfg["imgsz"] = self.cfg.imgsz
        if "batch" not in train_cfg and hasattr(self.cfg, "batch"):
            train_cfg["batch"] = self.cfg.batch
        if "device" not in train_cfg and hasattr(self.cfg, "device"):
            train_cfg["device"] = self.cfg.device
        if "seed" not in train_cfg and hasattr(self.cfg, "seed"):
            train_cfg["seed"] = self.cfg.seed

        if ultra_cfg.get("resume") and "resume" not in train_cfg:
            train_cfg["resume"] = True

        if "imgsz" in train_cfg:
            imgsz = train_cfg["imgsz"]
            if isinstance(imgsz, int):
                assert imgsz == TARGET_W, "train imgsz int must match target width=640"
            else:
                assert tuple(imgsz) == (TARGET_H, TARGET_W), "train imgsz must be (352, 640)"
        train_cfg["imgsz"] = (TARGET_H, TARGET_W)

        if "multi_scale" in train_cfg:
            assert train_cfg["multi_scale"] is False, "multi_scale must be False"
        train_cfg["multi_scale"] = False

        train_cfg.setdefault("task", "segment")

        data_loader_cfg = getattr(self.cfg, "data_loader", None)
        val_loader_cfg = getattr(self.cfg, "val_data_loader", None)
        steps_per_epoch = None
        if data_loader_cfg and val_loader_cfg:
            list_dir = Path(getattr(self.cfg, "list_dir", Path(self.cfg.canonical["yolo_dataset_dir"]) / "lists"))
            train_loader = build_dataloader(data_loader_cfg)
            val_loader = build_dataloader(val_loader_cfg)
            train_dataset = getattr(train_loader, "dataset", train_loader)
            val_dataset = getattr(val_loader, "dataset", val_loader)
            steps_per_epoch = len(train_loader)
            write_yolo_list_from_dataset(train_dataset, list_dir / "train.txt", require_labels=True)
            write_yolo_list_from_dataset(val_dataset, list_dir / "val.txt", require_labels=True)
            data_yaml = Path(self.cfg.canonical.get("data_yaml_path"))
            write_data_yaml_with_lists(
                data_yaml,
                list_dir / "train.txt",
                list_dir / "val.txt",
                self.cfg.canonical.get("class_names", ("drivable",)),
            )
            train_cfg["data"] = str(data_yaml)

        if val_every is not None:
            train_cfg["val"] = False

        if max_steps is not None and steps_per_epoch:
            epochs = int(math.ceil(float(max_steps) / float(steps_per_epoch)))
            train_cfg["epochs"] = max(1, epochs)

        model.train(**train_cfg)
