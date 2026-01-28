"""Shared preprocessing (letterbox/resize + normalize)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import cv2
import numpy as np


TARGET_W = 640
TARGET_H = 352
FIXED_SHAPE = (TARGET_H, TARGET_W)  # (H, W)
COLOR_MODE = "RGB"
STRIDE = 32


@dataclass
class LetterboxMeta:
    ratio: float
    pad_w: int
    pad_h: int
    new_w: int
    new_h: int
    in_w: int
    in_h: int
    orig_w: int
    orig_h: int


def bgr_to_nv12_flat(bgr: np.ndarray) -> np.ndarray:
    """Convert BGR (H,W,3) to NV12 flat buffer (uint8)."""
    h, w = bgr.shape[:2]
    if h % 2 != 0 or w % 2 != 0:
        raise ValueError(f"NV12 requires even H/W, got {h}x{w}")
    yuv_i420 = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)
    y = yuv_i420[0:h, :]
    u = yuv_i420[h : h + h // 4, :].reshape(h // 2, w // 2)
    v = yuv_i420[h + h // 4 : h + h // 2, :].reshape(h // 2, w // 2)
    uv = np.empty((h // 2, w), dtype=np.uint8)
    uv[:, 0::2] = u
    uv[:, 1::2] = v
    nv12 = np.vstack([y, uv])
    return np.ascontiguousarray(nv12).reshape(-1)


def letterbox(
    image: np.ndarray,
    new_shape: Tuple[int, int],
    color: Tuple[int, int, int] = (114, 114, 114),
    auto: bool = False,
    scale_fill: bool = False,
    scale_up: bool = False,
    stride: int = 32,
    center: bool = True,
) -> Tuple[np.ndarray, LetterboxMeta]:
    """Ultralytics-style letterbox resize + pad."""
    orig_h, orig_w = image.shape[:2]
    in_h, in_w = new_shape

    r = min(in_h / orig_h, in_w / orig_w)
    if not scale_up:
        r = min(r, 1.0)
    new_w, new_h = int(round(orig_w * r)), int(round(orig_h * r))

    if scale_fill:
        new_w, new_h = in_w, in_h
        r = min(in_w / orig_w, in_h / orig_h)

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_w = in_w - new_w
    pad_h = in_h - new_h

    if auto:
        pad_w = pad_w % stride
        pad_h = pad_h % stride

    if center:
        left = pad_w // 2
        right = pad_w - left
        top = pad_h // 2
        bottom = pad_h - top
    else:
        left, top = 0, 0
        right, bottom = pad_w, pad_h

    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)

    meta = LetterboxMeta(
        ratio=r,
        pad_w=left,
        pad_h=top,
        new_w=new_w,
        new_h=new_h,
        in_w=in_w,
        in_h=in_h,
        orig_w=orig_w,
        orig_h=orig_h,
    )
    return padded, meta


def letterbox_bgr(bgr: np.ndarray, cfg: dict[str, Any]) -> Tuple[np.ndarray, LetterboxMeta]:
    mode = cfg.get("mode", "letterbox")
    new_shape = tuple(cfg.get("new_shape", FIXED_SHAPE))
    stride = int(cfg.get("stride", STRIDE))
    auto = bool(cfg.get("auto", False))
    scale_fill = bool(cfg.get("scale_fill", False))
    scale_up = bool(cfg.get("scale_up", False))
    center = bool(cfg.get("center", True))

    assert new_shape == FIXED_SHAPE, f"preprocess new_shape must be {FIXED_SHAPE}, got {new_shape}"
    assert stride == STRIDE, f"preprocess stride must be {STRIDE}, got {stride}"
    assert not auto, "preprocess auto must be False for fixed shape"
    assert not scale_fill, "preprocess scale_fill must be False for fixed shape"
    # Allow scale_up to match reference letterbox behavior if enabled.

    if mode == "letterbox":
        resized, meta = letterbox(
            bgr,
            new_shape=FIXED_SHAPE,
            color=(114, 114, 114),
            auto=False,
            scale_fill=False,
            scale_up=scale_up,
            stride=STRIDE,
            center=center,
        )
    elif mode == "resize":
        in_h, in_w = FIXED_SHAPE
        resized = cv2.resize(bgr, (in_w, in_h), interpolation=cv2.INTER_LINEAR)
        orig_h, orig_w = bgr.shape[:2]
        meta = LetterboxMeta(
            ratio=min(in_h / orig_h, in_w / orig_w),
            pad_w=0,
            pad_h=0,
            new_w=in_w,
            new_h=in_h,
            in_w=in_w,
            in_h=in_h,
            orig_w=orig_w,
            orig_h=orig_h,
        )
    else:
        raise ValueError(f"Unknown preprocess mode: {mode}")
    return resized, meta


def letterbox_mask(mask: np.ndarray, meta: LetterboxMeta, fill: int = 0) -> np.ndarray:
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    mask = mask.astype(np.uint8, copy=False)
    resized = cv2.resize(mask, (meta.new_w, meta.new_h), interpolation=cv2.INTER_NEAREST)
    top = meta.pad_h
    left = meta.pad_w
    bottom = meta.in_h - meta.new_h - top
    right = meta.in_w - meta.new_w - left
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=fill)
    assert padded.shape[:2] == (meta.in_h, meta.in_w), (
        f"mask letterbox shape mismatch: {(padded.shape[0], padded.shape[1])} vs {(meta.in_h, meta.in_w)}"
    )
    return padded


def preprocess_image(bgr: np.ndarray, cfg: dict[str, Any]) -> Tuple[np.ndarray, LetterboxMeta]:
    resized, meta = letterbox_bgr(bgr, cfg)

    color = str(cfg.get("color", COLOR_MODE)).upper()
    assert color == COLOR_MODE, f"preprocess color must be {COLOR_MODE}, got {color}"
    if color == "RGB":
        resized = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    elif color != "BGR":
        raise ValueError(f"Unsupported color mode: {color}")

    assert resized.shape[:2] == (TARGET_H, TARGET_W), f"preprocess output must be {(TARGET_H, TARGET_W)}, got {resized.shape[:2]}"

    x = resized
    if cfg.get("to_float", True):
        x = x.astype(np.float32)
        normalize = cfg.get("normalize", "0_1")
        if normalize == "0_1":
            x = x / 255.0
        elif normalize == "mean_std":
            mean = np.array(cfg.get("mean", (0.0, 0.0, 0.0)), dtype=np.float32)
            std = np.array(cfg.get("std", (1.0, 1.0, 1.0)), dtype=np.float32)
            x = x / 255.0
            x = (x - mean) / std
        elif normalize == "none":
            pass
        else:
            raise ValueError(f"Unknown normalize mode: {normalize}")
    else:
        x = x.copy()

    x = np.transpose(x, (2, 0, 1))[None, ...]  # NCHW
    x = np.ascontiguousarray(x)
    assert x.shape == (1, 3, TARGET_H, TARGET_W), f"tensor shape must be 1x3x{TARGET_H}x{TARGET_W}, got {x.shape}"
    return x, meta


def preprocess_fixed_640x352(
    bgr: np.ndarray,
    cfg: dict[str, Any],
    mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, LetterboxMeta] | Tuple[np.ndarray, np.ndarray, LetterboxMeta]:
    """Single-source preprocess for fixed 640x352 input."""
    x, meta = preprocess_image(bgr, cfg)
    if mask is None:
        return x, meta
    mask_352x640 = letterbox_mask(mask, meta)
    return x, mask_352x640, meta
