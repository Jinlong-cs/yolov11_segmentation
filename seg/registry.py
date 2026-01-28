"""Lightweight registry for stage runners."""

from __future__ import annotations

from typing import Any, Callable, Dict, Type

REGISTRY: Dict[str, Type[Any]] = {}


def register(name: str | None = None) -> Callable[[Type[Any]], Type[Any]]:
    def _wrap(cls: Type[Any]) -> Type[Any]:
        key = name or cls.__name__
        REGISTRY[key] = cls
        return cls

    return _wrap


def build(cfg_dict: Dict[str, Any], cfg_module: Any) -> Any:
    if not isinstance(cfg_dict, dict):
        raise ValueError("Runner config must be a dict.")
    runner_type = cfg_dict.get("type")
    if not runner_type:
        raise ValueError("Runner config missing 'type'.")
    cls = REGISTRY.get(runner_type)
    if cls is None:
        raise KeyError(f"Runner type not registered: {runner_type}")
    return cls(cfg_dict, cfg_module)

