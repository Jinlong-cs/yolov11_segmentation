"""Python config loader with lightweight CLI overrides."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
from typing import Any, Iterable


def load_config(path: str | Path) -> Any:
    cfg_path = Path(path).expanduser().resolve()
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config not found: {cfg_path}")
    spec = importlib.util.spec_from_file_location("seg_cfg", cfg_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load config: {cfg_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _parse_value(raw: str) -> Any:
    low = raw.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low == "none":
        return None
    try:
        return ast.literal_eval(raw)
    except Exception:
        return raw


def _set_by_path(root: Any, keys: list[str], value: Any) -> None:
    cur = root
    for k in keys[:-1]:
        if isinstance(cur, dict):
            if k not in cur:
                print(f"[warn] create dict key: {k}")
                cur[k] = {}
            cur = cur[k]
        else:
            if not hasattr(cur, k):
                print(f"[warn] create attr: {k}")
                setattr(cur, k, {})
            cur = getattr(cur, k)
    last = keys[-1]
    if isinstance(cur, dict):
        cur[last] = value
    else:
        setattr(cur, last, value)


def apply_opts(cfg: Any, opts: Iterable[str] | None) -> Any:
    if not opts:
        return cfg
    for opt in opts:
        if "=" not in opt:
            print(f"[warn] skip invalid opt (missing '='): {opt}")
            continue
        key, raw = opt.split("=", 1)
        keys = [k for k in key.strip().split(".") if k]
        if not keys:
            print(f"[warn] skip invalid opt key: {opt}")
            continue
        value = _parse_value(raw.strip())
        _set_by_path(cfg, keys, value)
    return cfg

