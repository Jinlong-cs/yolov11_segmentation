"""Visualization helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np


def overlay_mask_bgr(
    image_bgr: np.ndarray,
    mask01: np.ndarray,
    alpha: float = 0.4,
    color_bgr: Tuple[int, int, int] = (0, 255, 0),
) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    m = mask01.astype(np.uint8)
    if m.shape[:2] != (h, w):
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
    mask_bool = m.astype(bool)

    color = np.zeros_like(image_bgr, dtype=np.uint8)
    color[:] = np.array(color_bgr, dtype=np.uint8)
    blended = cv2.addWeighted(image_bgr, 1.0 - alpha, color, alpha, 0.0)

    out = image_bgr.copy()
    out[mask_bool] = blended[mask_bool]
    return out


def make_panel_left_to_right(
    original: np.ndarray,
    mask_vis_bgr: np.ndarray,
    overlay: np.ndarray,
    max_width: Optional[int] = 1920,
) -> np.ndarray:
    h = min(original.shape[0], mask_vis_bgr.shape[0], overlay.shape[0])

    def resize_to_h(im):
        if im.shape[0] == h:
            return im
        new_w = int(im.shape[1] * (h / im.shape[0]))
        return cv2.resize(im, (new_w, h), interpolation=cv2.INTER_AREA)

    a = resize_to_h(original)
    b = resize_to_h(mask_vis_bgr)
    c = resize_to_h(overlay)

    panel = np.concatenate([a, b, c], axis=1)
    if max_width is not None and panel.shape[1] > max_width:
        scale = max_width / panel.shape[1]
        panel = cv2.resize(panel, (max_width, int(panel.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    return panel


def save_visuals(
    bgr: np.ndarray,
    mask01: np.ndarray,
    out_root: Path,
    stem: str,
    rel_subdir: Path,
    visualize: dict,
    prob: Optional[np.ndarray] = None,
) -> None:
    save_mask = bool(visualize.get("save_mask", True))
    save_overlay = bool(visualize.get("save_overlay", True))
    save_panel = bool(visualize.get("save_panel", False))
    save_prob = bool(visualize.get("save_prob", False))
    save_prob_png = bool(visualize.get("save_prob_png", False))
    save_prob_npy = bool(visualize.get("save_prob_npy", True))
    alpha = float(visualize.get("overlay_alpha", 0.4))
    max_panel_width = visualize.get("max_panel_width", 1920)

    if save_mask:
        mask_dir = out_root / "mask" / rel_subdir
        mask_dir.mkdir(parents=True, exist_ok=True)
        mask_png = (mask01 * 255).astype(np.uint8)
        cv2.imwrite(str(mask_dir / f"{stem}.png"), mask_png)

    if save_overlay or save_panel:
        overlay = overlay_mask_bgr(bgr, mask01, alpha=alpha)

    if save_overlay:
        ov_dir = out_root / "overlay" / rel_subdir
        ov_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(ov_dir / f"{stem}.jpg"), overlay)

    if save_panel:
        panel_dir = out_root / "panel" / rel_subdir
        panel_dir.mkdir(parents=True, exist_ok=True)
        mask_vis = cv2.cvtColor((mask01 * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        panel = make_panel_left_to_right(bgr, mask_vis, overlay, max_width=max_panel_width)
        cv2.imwrite(str(panel_dir / f"{stem}.jpg"), panel)

    if save_prob and prob is not None:
        prob_dir = out_root / "prob" / rel_subdir
        prob_dir.mkdir(parents=True, exist_ok=True)
        prob_f = prob.astype(np.float32, copy=False)
        if save_prob_npy:
            np.save(str(prob_dir / f"{stem}.npy"), prob_f)
        if save_prob_png:
            prob_vis = np.clip(prob_f * 255.0, 0, 255).astype(np.uint8)
            cv2.imwrite(str(prob_dir / f"{stem}.png"), prob_vis)
