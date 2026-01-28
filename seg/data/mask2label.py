"""Binary mask to YOLO polygon labels."""

from __future__ import annotations

from pathlib import Path
from typing import List

import cv2
import numpy as np


def mask_to_polygons(
    mask01: np.ndarray,
    min_area: int = 200,
    approx_eps_ratio: float = 0.002,
    keep_largest_only: bool = False,
) -> List[np.ndarray]:
    m = (mask01.astype(np.uint8) > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return []

    if keep_largest_only:
        contours = [max(contours, key=cv2.contourArea)]

    polys: List[np.ndarray] = []
    for c in contours:
        if cv2.contourArea(c) < min_area:
            continue
        peri = cv2.arcLength(c, True)
        eps = max(1.0, approx_eps_ratio * peri)
        approx = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
        if approx.shape[0] >= 3:
            polys.append(approx)
    return polys


def poly_to_yolo_line(poly: np.ndarray, w: int, h: int, cls_id: int = 0) -> str:
    xy = poly.astype(np.float32)
    xy[:, 0] = np.clip(xy[:, 0] / float(w), 0.0, 1.0)
    xy[:, 1] = np.clip(xy[:, 1] / float(h), 0.0, 1.0)
    coords = " ".join(f"{x:.6f} {y:.6f}" for x, y in xy)
    return f"{cls_id} {coords}"


def mask_to_yolo_lines(
    mask01: np.ndarray,
    min_area: int = 200,
    approx_eps_ratio: float = 0.002,
    keep_largest_only: bool = False,
    cls_id: int = 0,
) -> List[str]:
    h, w = mask01.shape[:2]
    polys = mask_to_polygons(mask01, min_area=min_area, approx_eps_ratio=approx_eps_ratio, keep_largest_only=keep_largest_only)
    return [poly_to_yolo_line(p, w, h, cls_id=cls_id) for p in polys]


def write_yolo_label(path: Path, lines: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines)
    if text:
        text += "\n"
    path.write_text(text)

