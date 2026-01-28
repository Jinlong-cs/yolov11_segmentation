"""Shared postprocess for semantic union mask."""

from __future__ import annotations

from typing import Iterable, Optional, Tuple

import cv2
import numpy as np

from .preprocess import LetterboxMeta, TARGET_H, TARGET_W


def _as_numpy(mask) -> np.ndarray:
    if mask is None:
        return None
    if hasattr(mask, "detach"):
        mask = mask.detach().cpu().numpy()
    return np.asarray(mask)


def unletterbox_prob(prob_in: np.ndarray, meta: LetterboxMeta) -> np.ndarray:
    assert meta.in_h == TARGET_H and meta.in_w == TARGET_W, (
        f"letterbox meta size mismatch: {(meta.in_h, meta.in_w)} vs {(TARGET_H, TARGET_W)}"
    )
    x0, y0 = meta.pad_w, meta.pad_h
    x1, y1 = x0 + meta.new_w, y0 + meta.new_h
    prob_crop = prob_in[y0:y1, x0:x1]
    return cv2.resize(prob_crop, (meta.orig_w, meta.orig_h), interpolation=cv2.INTER_LINEAR)


def merge_union_prob(
    union_prob: Optional[np.ndarray],
    mask_prob: np.ndarray,
    bbox: Optional[Tuple[int, int, int, int]] = None,
) -> np.ndarray:
    mask_prob = mask_prob.astype(np.float32, copy=False)
    if union_prob is None:
        union_prob = np.zeros_like(mask_prob, dtype=np.float32)

    if bbox is None:
        np.maximum(union_prob, mask_prob, out=union_prob)
    else:
        x1, y1, x2, y2 = bbox
        roi = union_prob[y1:y2, x1:x2]
        np.maximum(roi, mask_prob, out=roi)
        union_prob[y1:y2, x1:x2] = roi
    return union_prob


def _filter_components(mask01: np.ndarray, keep_largest_only: bool, min_area: int) -> np.ndarray:
    if not keep_largest_only and min_area <= 0:
        return mask01

    m = (mask01 > 0).astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros_like(mask01, dtype=np.uint8)

    if keep_largest_only:
        contours = [max(contours, key=cv2.contourArea)]

    out = np.zeros_like(mask01, dtype=np.uint8)
    for c in contours:
        if cv2.contourArea(c) < min_area:
            continue
        cv2.drawContours(out, [c], -1, color=1, thickness=-1)
    return out


def union_from_prob_map(
    union_prob: Optional[np.ndarray],
    thr: float,
    orig_shape: Optional[Tuple[int, int]] = None,
    letterbox_meta: Optional[LetterboxMeta] = None,
    keep_largest_only: bool = False,
    min_area: int = 0,
) -> np.ndarray:
    if union_prob is None:
        if letterbox_meta is not None:
            union_prob = np.zeros((letterbox_meta.in_h, letterbox_meta.in_w), dtype=np.float32)
        elif orig_shape is not None:
            union_prob = np.zeros((orig_shape[0], orig_shape[1]), dtype=np.float32)
        else:
            raise ValueError("union_prob is None and no shape info provided")

    if letterbox_meta is not None:
        union_prob = unletterbox_prob(union_prob, letterbox_meta)
    elif orig_shape is not None:
        assert union_prob.shape[:2] == orig_shape, (
            "missing letterbox meta for unletterbox; input sizes mismatch"
        )

    mask01 = (union_prob >= float(thr)).astype(np.uint8)
    mask01 = _filter_components(mask01, keep_largest_only=keep_largest_only, min_area=min_area)
    return mask01


def union_from_mask_tensor(
    mask_nhw,
    thr: float,
    orig_shape: Optional[Tuple[int, int]] = None,
    letterbox_meta: Optional[LetterboxMeta] = None,
    keep_largest_only: bool = False,
    min_area: int = 0,
) -> np.ndarray:
    if mask_nhw is None:
        return union_from_prob_map(None, thr, orig_shape, letterbox_meta, keep_largest_only, min_area)

    if isinstance(mask_nhw, (list, tuple)):
        union_prob = None
        for m in mask_nhw:
            m_np = _as_numpy(m)
            if m_np is None:
                continue
            if m_np.ndim == 3:
                for i in range(m_np.shape[0]):
                    union_prob = merge_union_prob(union_prob, m_np[i])
            else:
                union_prob = merge_union_prob(union_prob, m_np)
        return union_from_prob_map(union_prob, thr, orig_shape, letterbox_meta, keep_largest_only, min_area)

    masks = _as_numpy(mask_nhw)
    if masks.ndim == 2:
        union_prob = masks.astype(np.float32, copy=False)
    else:
        union_prob = masks.astype(np.float32, copy=False).max(axis=0)
    return union_from_prob_map(union_prob, thr, orig_shape, letterbox_meta, keep_largest_only, min_area)


def union_from_ultralytics(
    results,
    thr: float,
    orig_shape: Optional[Tuple[int, int]] = None,
    letterbox_meta: Optional[LetterboxMeta] = None,
    keep_largest_only: bool = False,
    min_area: int = 0,
) -> np.ndarray:
    if results is None:
        return union_from_prob_map(None, thr, orig_shape, letterbox_meta, keep_largest_only, min_area)

    if hasattr(results, "orig_shape"):
        orig_shape = results.orig_shape

    masks = None
    if getattr(results, "masks", None) is not None:
        masks = results.masks.data

    return union_from_mask_tensor(
        masks,
        thr,
        orig_shape=orig_shape,
        letterbox_meta=letterbox_meta,
        keep_largest_only=keep_largest_only,
        min_area=min_area,
    )
