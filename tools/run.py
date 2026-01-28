"""Unified entrypoint for SegPlus pipeline stages."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from seg.config_loader import apply_opts, load_config
from seg.registry import build
import seg.runners  # noqa: F401


STAGES = [
    "train",
    "predict",
    "export_onnx",
    "save_calib_data",
    "float_onnx_predict",
    "quant_onnx_predict",
    "quant_consistency",
    "generate_pseudo_labels",
]


def run_stage(stage: str, cfg_path: str, opts: list[str] | None) -> None:
    cfg = load_config(cfg_path)
    apply_opts(cfg, opts)
    key = f"{stage}_runner"
    if not hasattr(cfg, key):
        raise AttributeError(f"Config missing runner: {key}")
    runner_cfg = getattr(cfg, key)
    runner = build(runner_cfg, cfg)
    runner.run()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=STAGES)
    ap.add_argument("-c", "--config", default="configs/SegPlus.py")
    ap.add_argument("--opts", nargs="*", default=None, help="Override config: key=value a.b.c=value")
    args = ap.parse_args()

    run_stage(args.stage, args.config, args.opts)


if __name__ == "__main__":
    main()
