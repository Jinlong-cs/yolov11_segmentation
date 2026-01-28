"""Ultralytics and ONNX prediction runners."""

from __future__ import annotations

import time
import random
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import cv2
import numpy as np

try:
    from tqdm import tqdm
except Exception:
    tqdm = None

from ultralytics import YOLO

try:
    import onnxruntime as ort
except Exception:
    ort = None

try:
    from horizon_tc_ui import HB_ONNXRuntime
except Exception:
    HB_ONNXRuntime = None

from ..data.dataloader import build_dataloader, get_image_paths_from_dataset
from ..pipeline import postprocess
from ..pipeline.preprocess import TARGET_H, TARGET_W, bgr_to_nv12_flat, letterbox_bgr, preprocess_fixed_640x352
from ..pipeline.vis import save_visuals
from ..registry import register


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def iter_images(src: Path, recursive: bool = False) -> Iterable[Path]:
    if src.is_file():
        if src.suffix.lower() in {".txt", ".list"}:
            root = src.parent
            for line in src.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                p = Path(parts[0])
                if not p.is_absolute():
                    p = root / p
                if p.is_file() and p.suffix.lower() in IMG_EXTS:
                    yield p
            return
        yield src
        return
    if not src.exists():
        raise FileNotFoundError(f"source not found: {src}")
    pattern = "**/*" if recursive else "*"
    for p in sorted(src.glob(pattern)):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            yield p


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32, copy=False)
    return 1.0 / (1.0 + np.exp(-x))


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x.astype(np.float32, copy=False)
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def iou_xyxy(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x1 = np.maximum(a[0], b[:, 0])
    y1 = np.maximum(a[1], b[:, 1])
    x2 = np.minimum(a[2], b[:, 2])
    y2 = np.minimum(a[3], b[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, a[2] - a[0]) * np.maximum(0.0, a[3] - a[1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    return inter / (area_a + area_b - inter + 1e-9)


def nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thres: float, max_det: int) -> np.ndarray:
    if boxes.size == 0:
        return np.zeros((0,), dtype=np.int32)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0 and len(keep) < max_det:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        ious = iou_xyxy(boxes[i], boxes[rest])
        order = rest[ious <= iou_thres]
    return np.array(keep, dtype=np.int32)


class OnnxSegInfer:
    def __init__(
        self,
        onnx_path: str,
        providers: Optional[List[str]] = None,
        backend: str = "ort",
        output_layout: str = "auto",
    ) -> None:
        self.backend = backend
        self.output_layout = output_layout
        self.sess = None
        self.input_name = ""
        self.input_type = ""
        self.input_type_raw = ""
        self.output_names: List[str] = []
        self.input_shape: Optional[List[int]] = None
        self.in_h: Optional[int] = None
        self.in_w: Optional[int] = None
        self.input_scale: Optional[float] = None
        self.input_zero_point: Optional[float] = None
        self.force_input_dtype: Optional[str] = None
        self.force_input_scale: Optional[float] = None
        self.force_input_zero_point: Optional[float] = None

        if backend == "auto":
            if ort is not None:
                try:
                    self._init_ort(onnx_path, providers)
                    self.backend = "ort"
                except Exception as e:
                    if HB_ONNXRuntime is None:
                        raise RuntimeError(f"onnxruntime init failed: {e}") from e
                    self._init_horizon(onnx_path)
                    self.backend = "horizon"
            else:
                self._init_horizon(onnx_path)
                self.backend = "horizon"
        elif backend == "horizon":
            self._init_horizon(onnx_path)
            self.backend = "horizon"
        else:
            self._init_ort(onnx_path, providers)
            self.backend = "ort"

        if self.in_h is not None and self.in_w is not None:
            if (self.in_h, self.in_w) != (TARGET_H, TARGET_W):
                print(f"[warn] ONNX input {(self.in_h, self.in_w)} != {(TARGET_H, TARGET_W)}")

    def _init_ort(self, onnx_path: str, providers: Optional[List[str]]) -> None:
        if ort is None:
            raise RuntimeError("onnxruntime is not installed")
        providers = providers or ["CPUExecutionProvider"]
        sess_opts = ort.SessionOptions()
        sess_opts.log_severity_level = 3
        self.sess = ort.InferenceSession(onnx_path, sess_options=sess_opts, providers=providers)
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        self.input_type_raw = str(inp.type)
        self.input_type = self._normalize_input_type(self.input_type_raw)
        self.input_shape = list(inp.shape) if isinstance(inp.shape, (list, tuple)) else None
        self.output_names = [o.name for o in self.sess.get_outputs()]
        self.in_h, self.in_w = self._infer_hw(self.input_shape)

    def _init_horizon(self, onnx_path: str) -> None:
        if HB_ONNXRuntime is None:
            raise RuntimeError("horizon_tc_ui is not installed")
        self.sess = HB_ONNXRuntime(model_file=onnx_path)
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        self.input_type_raw = str(getattr(inp, "type", ""))
        self.input_type = self._normalize_input_type(self.input_type_raw)
        self.input_shape = list(getattr(inp, "shape", []))
        self.input_scale = self._get_first_val(getattr(inp, "scale", None))
        if self.input_scale is None:
            self.input_scale = self._get_first_val(getattr(inp, "scales", None))
        self.input_zero_point = self._get_first_val(getattr(inp, "zero_point", None))
        if self.input_zero_point is None:
            self.input_zero_point = self._get_first_val(getattr(inp, "zero_points", None))
        self.output_names = [o.name for o in self.sess.get_outputs()]
        self.in_h, self.in_w = self._infer_hw(self.input_shape)

    def _get_first_val(self, value) -> Optional[float]:
        if value is None:
            return None
        if isinstance(value, (list, tuple, np.ndarray)):
            if len(value) == 0:
                return None
            return float(value[0])
        try:
            return float(value)
        except Exception:
            return None

    def _normalize_input_type(self, raw: str) -> str:
        if raw is None:
            return ""
        s = str(raw).strip()
        if not s:
            return ""
        if s.isdigit():
            return {
                1: "float32",
                2: "uint8",
                3: "int8",
                4: "uint16",
                5: "int16",
                6: "int32",
                7: "int64",
                10: "float16",
                11: "float64",
                12: "uint32",
                13: "uint64",
                16: "bfloat16",
            }.get(int(s), s)
        lower = s.lower()
        if lower.startswith("tensor(") and lower.endswith(")"):
            inner = lower[len("tensor(") : -1]
            return {
                "float": "float32",
                "double": "float64",
            }.get(inner, inner)
        return lower

    def _infer_hw(self, shape: Optional[List[int]]) -> Tuple[Optional[int], Optional[int]]:
        if not shape:
            return None, None
        if len(shape) == 4:
            if isinstance(shape[1], int) and shape[1] in (1, 3):
                return shape[2], shape[3]
            if isinstance(shape[-1], int) and shape[-1] in (1, 3):
                return shape[1], shape[2]
        dims = [d for d in shape if isinstance(d, int)]
        nv12_h = TARGET_H * 3 // 2
        if nv12_h in dims and TARGET_W in dims:
            return TARGET_H, TARGET_W
        return None, None

    def _guess_input_format(self) -> str:
        if self.input_shape:
            shape = self.input_shape
            nv12_h = TARGET_H * 3 // 2
            dims = [d for d in shape if isinstance(d, int)]
            if nv12_h in dims and TARGET_W in dims:
                return "nv12"
            if len(shape) == 4:
                if isinstance(shape[1], int) and shape[1] in (1, 3):
                    return "nchw"
                if isinstance(shape[-1], int) and shape[-1] in (1, 3):
                    return "nhwc"
        return "nchw"

    def _reshape_nv12(self, nv12: np.ndarray, in_h: int, in_w: int) -> np.ndarray:
        if not self.input_shape:
            return nv12
        nv12_h = in_h * 3 // 2
        shape = self.input_shape
        dims = [d if isinstance(d, int) else None for d in shape]
        if len(dims) == 1 and dims[0] in (None, nv12_h * in_w):
            return nv12.reshape(-1)
        if len(dims) == 2 and dims[0] in (None, nv12_h) and dims[1] in (None, in_w):
            return nv12.reshape(nv12_h, in_w)
        if len(dims) == 3 and dims[0] in (None, 1) and dims[1] in (None, nv12_h) and dims[2] in (None, in_w):
            return nv12.reshape(1, nv12_h, in_w)
        if len(dims) == 4:
            if dims[0] in (None, 1) and dims[1] in (None, 1) and dims[2] in (None, nv12_h) and dims[3] in (None, in_w):
                return nv12.reshape(1, 1, nv12_h, in_w)
            if dims[0] in (None, 1) and dims[1] in (None, nv12_h) and dims[2] in (None, in_w) and dims[3] in (None, 1):
                return nv12.reshape(1, nv12_h, in_w, 1)
        return nv12

    def preprocess(
        self, bgr: np.ndarray, preprocess_cfg: dict, input_format: str = "auto"
    ) -> Tuple[np.ndarray, object]:
        input_format = (input_format or "auto").lower()
        if input_format == "auto":
            input_format = self._guess_input_format()

        if input_format == "nv12":
            lb_bgr, meta = letterbox_bgr(bgr, preprocess_cfg)
            nv12 = bgr_to_nv12_flat(lb_bgr)
            x = self._reshape_nv12(nv12, meta.in_h, meta.in_w)
            if self.in_h is None or self.in_w is None:
                self.in_h, self.in_w = meta.in_h, meta.in_w
            return x.astype(np.uint8, copy=False), meta

        x, meta = preprocess_fixed_640x352(bgr, preprocess_cfg)
        if input_format == "nhwc":
            x = np.transpose(x, (0, 2, 3, 1))

        if self.in_h is None or self.in_w is None:
            self.in_h, self.in_w = meta.in_h, meta.in_w

        dtype_key = (self.force_input_dtype or self.input_type or "").lower()
        if dtype_key == "auto":
            dtype_key = (self.input_type or "").lower()
        scale = self.force_input_scale if self.force_input_scale is not None else self.input_scale
        zero_point = self.force_input_zero_point if self.force_input_zero_point is not None else self.input_zero_point
        if "uint8" in dtype_key:
            if scale is None:
                if preprocess_cfg.get("normalize") == "0_1":
                    scale = 1.0 / 255.0
                else:
                    scale = 1.0
            if zero_point is None:
                zero_point = 0.0
            q = np.rint(x.astype(np.float32, copy=False) / scale + zero_point)
            x = np.clip(q, 0, 255).astype(np.uint8)
        elif "int8" in dtype_key:
            if scale is None:
                if preprocess_cfg.get("normalize") == "0_1":
                    scale = 1.0 / 127.0
                else:
                    scale = 1.0
            if zero_point is None:
                zero_point = 0.0
            q = np.rint(x.astype(np.float32, copy=False) / scale + zero_point)
            x = np.clip(q, -128, 127).astype(np.int8)
        else:
            x = x.astype(np.float32, copy=False)
        return x, meta

    def run(self, inp: np.ndarray) -> List[np.ndarray]:
        if self.backend == "horizon":
            feeds = {self.input_name: inp}
            return self.sess.run(self.output_names, feeds)
        return self.sess.run(None, {self.input_name: inp})

    def _get10(self, outputs: List[np.ndarray]) -> List[np.ndarray]:
        keys = [
            "cls_s8",
            "box_s8",
            "mc_s8",
            "cls_s16",
            "box_s16",
            "mc_s16",
            "cls_s32",
            "box_s32",
            "mc_s32",
            "proto",
        ]
        if all(k in self.output_names for k in keys):
            name_to_out = {n: o for n, o in zip(self.output_names, outputs)}
            return [name_to_out[k] for k in keys]
        if len(outputs) != 10:
            raise RuntimeError(f"Expected 10 outputs, got {len(outputs)}: {self.output_names}")
        return outputs

    def _as_proto_hwc(self, proto: np.ndarray) -> np.ndarray:
        if proto.ndim == 4:
            proto = proto[0]
        if proto.ndim == 3:
            if proto.shape[0] == 32 and proto.shape[1] != 32:
                proto = np.transpose(proto, (1, 2, 0))
        if proto.ndim != 3:
            raise RuntimeError(f"Unexpected proto shape: {proto.shape}")
        return proto

    def _as_head_hwc(self, arr: np.ndarray) -> np.ndarray:
        if arr.ndim == 4:
            arr = arr[0]
        if arr.ndim != 3:
            raise RuntimeError(f"Unexpected head shape: {arr.shape}")
        if self.output_layout == "nchw":
            return np.transpose(arr, (1, 2, 0))
        if self.output_layout == "nhwc":
            return arr
        # auto: detect (C,H,W)
        c, h, w = arr.shape
        if c in (1, 3, 32, 64) and h in (11, 22, 44, 160) and w in (20, 40, 80, 160):
            return np.transpose(arr, (1, 2, 0))
        return arr

    def _as_pred_nx(self, pred: np.ndarray) -> np.ndarray:
        if pred.ndim == 3:
            pred = pred[0]
        if pred.ndim != 2:
            raise RuntimeError(f"Unexpected pred shape: {pred.shape}")
        if pred.shape[0] < pred.shape[1] and pred.shape[0] <= 64:
            pred = pred.transpose(1, 0)
        return pred

    def decode_union_prob_v8(
        self,
        outputs: List[np.ndarray],
        meta,
        conf_thres: float = 0.25,
        iou_thres: float = 0.7,
        road_ids: Optional[List[int]] = None,
        max_det: int = 300,
        topk: int = 3000,
    ) -> np.ndarray:
        pred = self._as_pred_nx(outputs[0])
        proto = self._as_proto_hwc(outputs[1])
        proto_h, proto_w, proto_c = proto.shape

        nm = proto_c
        nc = pred.shape[1] - 4 - nm
        has_obj = False
        if nc <= 0:
            nc = pred.shape[1] - 5 - nm
            has_obj = True
        if nc <= 0:
            raise RuntimeError(f"Cannot infer class count from pred shape: {pred.shape}, proto_c={proto_c}")

        if has_obj:
            obj = pred[:, 4:5]
            cls = pred[:, 5 : 5 + nc]
        else:
            obj = None
            cls = pred[:, 4 : 4 + nc]

        if cls.min() < 0.0 or cls.max() > 1.0:
            cls = sigmoid(cls)
        if obj is not None:
            if obj.min() < 0.0 or obj.max() > 1.0:
                obj = sigmoid(obj)
            cls = cls * obj

        road_ids = road_ids or [0]
        valid_ids = [i for i in road_ids if 0 <= int(i) < nc]
        if not valid_ids:
            return np.zeros((self.in_h, self.in_w), dtype=np.float32)

        cls_sel = cls[:, valid_ids]
        scores = cls_sel.max(axis=1)
        keep = np.where(scores >= conf_thres)[0]
        if keep.size == 0:
            return np.zeros((self.in_h, self.in_w), dtype=np.float32)

        if keep.size > topk:
            sub = scores[keep]
            idx = np.argpartition(sub, -topk)[-topk:]
            keep = keep[idx]

        boxes = pred[keep, :4].astype(np.float32, copy=False)
        scores = scores[keep].astype(np.float32, copy=False)
        coeffs = pred[keep, 4 + nc + (1 if has_obj else 0) : 4 + nc + (1 if has_obj else 0) + nm]

        x = boxes[:, 0]
        y = boxes[:, 1]
        w = boxes[:, 2]
        h = boxes[:, 3]
        x1 = x - w / 2.0
        y1 = y - h / 2.0
        x2 = x1 + w
        y2 = y1 + h
        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)
        boxes_xyxy[:, [0, 2]] = np.clip(boxes_xyxy[:, [0, 2]], 0, self.in_w - 1)
        boxes_xyxy[:, [1, 3]] = np.clip(boxes_xyxy[:, [1, 3]], 0, self.in_h - 1)

        nms_idx = nms_xyxy(boxes_xyxy, scores, iou_thres=float(iou_thres), max_det=int(max_det))
        if nms_idx.size == 0:
            return np.zeros((self.in_h, self.in_w), dtype=np.float32)

        if meta is None:
            orig_h, orig_w = self.in_h, self.in_w
            pad_top, pad_left, new_h, new_w = 0, 0, self.in_h, self.in_w
        else:
            orig_h, orig_w = meta.orig_h, meta.orig_w
            pad_top, pad_left = meta.pad_h, meta.pad_w
            new_h, new_w = meta.new_h, meta.new_w

        scale_x = proto_w / float(self.in_w)
        scale_y = proto_h / float(self.in_h)

        prob_union = np.zeros((orig_h, orig_w), dtype=np.float32)
        for j in nms_idx:
            x1b, y1b, x2b, y2b = boxes_xyxy[j]

            mask_logit = np.tensordot(proto, coeffs[j], axes=([2], [0]))
            prob_m = sigmoid(mask_logit)

            x1p = int(np.floor(x1b * scale_x))
            y1p = int(np.floor(y1b * scale_y))
            x2p = int(np.ceil(x2b * scale_x))
            y2p = int(np.ceil(y2b * scale_y))
            x1p = int(np.clip(x1p, 0, proto_w))
            y1p = int(np.clip(y1p, 0, proto_h))
            x2p = int(np.clip(x2p, 0, proto_w))
            y2p = int(np.clip(y2p, 0, proto_h))

            if x2p > x1p and y2p > y1p:
                crop = np.zeros_like(prob_m, dtype=np.float32)
                crop[y1p:y2p, x1p:x2p] = prob_m[y1p:y2p, x1p:x2p]
                prob_m = crop

            prob_in = cv2.resize(prob_m, (self.in_w, self.in_h), interpolation=cv2.INTER_LINEAR)
            prob_crop = prob_in[pad_top : pad_top + new_h, pad_left : pad_left + new_w]
            prob = cv2.resize(prob_crop, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
            prob_union = np.maximum(prob_union, prob.astype(np.float32))

        return prob_union

    def decode_union_prob_binary(self, out: np.ndarray) -> np.ndarray:
        prob = np.asarray(out)
        if prob.ndim == 4:
            if prob.shape[1] == 1:
                prob = prob[0, 0]
            elif prob.shape[-1] == 1:
                prob = prob[0, :, :, 0]
            else:
                prob = prob[0]
        elif prob.ndim == 3:
            prob = prob[0]
        if prob.ndim != 2:
            raise RuntimeError(f"Unexpected binary output shape: {prob.shape}")
        prob = prob.astype(np.float32, copy=False)
        if prob.min() < 0.0 or prob.max() > 1.0:
            prob = sigmoid(prob)
        if prob.shape[:2] != (self.in_h, self.in_w):
            prob = cv2.resize(prob, (self.in_w, self.in_h), interpolation=cv2.INTER_LINEAR)
        return prob

    def decode_union_prob(
        self,
        outputs: List[np.ndarray],
        meta=None,
        conf_thres: float = 0.25,
        iou_thres: float = 0.7,
        road_ids: Optional[List[int]] = None,
        max_det: int = 300,
        topk: int = 3000,
    ) -> np.ndarray:
        if len(outputs) == 1:
            prob = self.decode_union_prob_binary(outputs[0])
            if meta is None:
                return prob
            return postprocess.unletterbox_prob(prob, meta)
        if len(outputs) == 2:
            return self.decode_union_prob_v8(outputs, meta, conf_thres, iou_thres, road_ids, max_det, topk)

        road_ids = road_ids or [0]
        cls8, box8, mc8, cls16, box16, mc16, cls32, box32, mc32, proto = self._get10(outputs)

        cls8 = self._as_head_hwc(cls8)
        box8 = self._as_head_hwc(box8)
        mc8 = self._as_head_hwc(mc8)
        cls16 = self._as_head_hwc(cls16)
        box16 = self._as_head_hwc(box16)
        mc16 = self._as_head_hwc(mc16)
        cls32 = self._as_head_hwc(cls32)
        box32 = self._as_head_hwc(box32)
        mc32 = self._as_head_hwc(mc32)
        proto = self._as_proto_hwc(proto)

        if meta is None:
            orig_h, orig_w = self.in_h, self.in_w
            pad_top, pad_left, new_h, new_w = 0, 0, self.in_h, self.in_w
        else:
            orig_h, orig_w = meta.orig_h, meta.orig_w
            pad_top, pad_left = meta.pad_h, meta.pad_w
            new_h, new_w = meta.new_h, meta.new_w

        conf_raw = None
        if 0.0 < conf_thres < 1.0:
            conf_raw = float(np.log(conf_thres / (1.0 - conf_thres)))

        strides = [
            (cls8, box8, mc8, 8),
            (cls16, box16, mc16, 16),
            (cls32, box32, mc32, 32),
        ]

        all_boxes = []
        all_scores = []
        all_mc = []

        reg_max = box8.shape[-1] // 4
        reg_weights = np.arange(reg_max, dtype=np.float32)

        for cls, box, mc, stride in strides:
            h, w, c = cls.shape
            cls_flat = cls.reshape(-1, c).astype(np.float32)
            box_flat = box.reshape(-1, 4 * reg_max).astype(np.float32)
            mc_flat = mc.reshape(-1, mc.shape[-1]).astype(np.float32)

            max_logit = np.max(cls_flat, axis=1) if c > 1 else cls_flat[:, 0]
            if conf_raw is not None:
                keep = np.flatnonzero(max_logit >= conf_raw)
            else:
                keep = np.flatnonzero(max_logit >= -1e9)
            if keep.size == 0:
                continue

            if keep.size > topk:
                sub = max_logit[keep]
                idx = np.argpartition(sub, -topk)[-topk:]
                keep = keep[idx]

            if c > 1:
                cid = np.argmax(cls_flat[keep], axis=1).astype(np.int32)
                score = sigmoid(np.max(cls_flat[keep], axis=1))
            else:
                cid = np.zeros((keep.size,), dtype=np.int32)
                score = sigmoid(cls_flat[keep, 0])

            ok = np.array([int(x) in road_ids for x in cid], dtype=bool)
            if not np.any(ok):
                continue
            keep2 = keep[ok]
            score = score[ok]
            mc_sel = mc_flat[keep2]

            dist = box_flat[keep2].reshape(-1, 4, reg_max)
            dist_prob = softmax(dist, axis=2)
            ltrb = np.sum(dist_prob * reg_weights[None, None, :], axis=2)

            xs = np.arange(w, dtype=np.float32) + 0.5
            ys = np.arange(h, dtype=np.float32) + 0.5
            gx, gy = np.meshgrid(xs, ys)
            grid = np.stack([gx.reshape(-1), gy.reshape(-1)], axis=1)
            g = grid[keep2]
            x1y1 = g - ltrb[:, 0:2]
            x2y2 = g + ltrb[:, 2:4]
            xyxy = np.hstack([x1y1, x2y2]) * float(stride)

            xyxy[:, [0, 2]] = np.clip(xyxy[:, [0, 2]], 0, self.in_w - 1)
            xyxy[:, [1, 3]] = np.clip(xyxy[:, [1, 3]], 0, self.in_h - 1)

            all_boxes.append(xyxy.astype(np.float32))
            all_scores.append(score.astype(np.float32))
            all_mc.append(mc_sel.astype(np.float32))

        if not all_boxes:
            return np.zeros((orig_h, orig_w), dtype=np.float32)

        boxes = np.concatenate(all_boxes, axis=0)
        scores = np.concatenate(all_scores, axis=0)
        mcs = np.concatenate(all_mc, axis=0)

        keep_idx = nms_xyxy(boxes, scores, iou_thres=float(iou_thres), max_det=int(max_det))
        if keep_idx.size == 0:
            return np.zeros((orig_h, orig_w), dtype=np.float32)

        boxes = boxes[keep_idx]
        mcs = mcs[keep_idx]

        proto_h, proto_w, _ = proto.shape
        scale_x = proto_w / float(self.in_w)
        scale_y = proto_h / float(self.in_h)

        prob_union = np.zeros((orig_h, orig_w), dtype=np.float32)
        for xyxy, coeff in zip(boxes, mcs):
            x1, y1, x2, y2 = xyxy.tolist()

            mask_logit = np.tensordot(proto, coeff, axes=([2], [0]))
            prob_m = sigmoid(mask_logit)

            x1p = int(np.floor(x1 * scale_x))
            y1p = int(np.floor(y1 * scale_y))
            x2p = int(np.ceil(x2 * scale_x))
            y2p = int(np.ceil(y2 * scale_y))
            x1p = int(np.clip(x1p, 0, proto_w))
            y1p = int(np.clip(y1p, 0, proto_h))
            x2p = int(np.clip(x2p, 0, proto_w))
            y2p = int(np.clip(y2p, 0, proto_h))

            if x2p > x1p and y2p > y1p:
                crop = np.zeros_like(prob_m, dtype=np.float32)
                crop[y1p:y2p, x1p:x2p] = prob_m[y1p:y2p, x1p:x2p]
                prob_m = crop

            prob_in = cv2.resize(prob_m, (self.in_w, self.in_h), interpolation=cv2.INTER_LINEAR)
            prob_crop = prob_in[pad_top : pad_top + new_h, pad_left : pad_left + new_w]
            prob = cv2.resize(prob_crop, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
            prob_union = np.maximum(prob_union, prob.astype(np.float32))

        return prob_union


@register("UltralyticsPredictRunner")
class UltralyticsPredictRunner:
    def __init__(self, runner_cfg, cfg) -> None:
        self.runner_cfg = runner_cfg
        self.cfg = cfg

    def run(self) -> None:
        ultra_cfg = self.runner_cfg.get("ultra", {})
        pred_cfg = dict(self.runner_cfg.get("predict", {}))
        post_cfg = dict(self.runner_cfg.get("postprocess", {}))
        vis_cfg = dict(self.runner_cfg.get("visualize", {}))
        preprocess_cfg = pred_cfg.pop("preprocess", None) or getattr(self.cfg, "preprocess", {})

        weights = pred_cfg.get("weights") or ultra_cfg.get("model")
        if weights is None and hasattr(self.cfg, "train") and isinstance(self.cfg.train, dict):
            project = self.cfg.train.get("project", "runs")
            name = self.cfg.train.get("name", "train")
            weights = str(Path(project) / name / "weights" / "best.pt")
        if weights is None:
            raise ValueError("predict weights not set")

        model = YOLO(weights)

        source = pred_cfg.pop("source")
        save_dir = Path(pred_cfg.pop("save_dir", "runs/predict"))
        save_dir.mkdir(parents=True, exist_ok=True)

        if "imgsz" in pred_cfg:
            imgsz = pred_cfg["imgsz"]
            if isinstance(imgsz, int):
                assert imgsz == TARGET_W, "Ultralytics imgsz int must match target width=640"
            else:
                assert tuple(imgsz) == (TARGET_H, TARGET_W), "Ultralytics imgsz must be (352, 640)"
        pred_cfg["imgsz"] = (TARGET_H, TARGET_W)

        max_samples = int(vis_cfg.get("max_samples", 0))

        results = model.predict(source=source, stream=True, **pred_cfg)
        count = 0
        for r in results:
            if max_samples and count >= max_samples:
                break
            img_path = Path(r.path)
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                print(f"[warn] cannot read: {img_path}")
                continue
            _, meta = preprocess_fixed_640x352(bgr, preprocess_cfg)

            mask01 = postprocess.union_from_ultralytics(
                r,
                thr=post_cfg.get("mask_thr", 0.5),
                letterbox_meta=meta,
                keep_largest_only=post_cfg.get("keep_largest_only", False),
                min_area=post_cfg.get("min_area", 0),
            )

            rel_subdir = Path(".")
            src_path = Path(source)
            if src_path.exists() and src_path.is_dir():
                try:
                    rel_subdir = img_path.relative_to(src_path).parent
                except Exception:
                    rel_subdir = Path(".")

            save_visuals(bgr, mask01, save_dir, img_path.stem, rel_subdir, vis_cfg)
            count += 1
        print(f"[done] saved {count} samples to {save_dir}")


@register("OnnxPredictRunner")
class OnnxPredictRunner:
    def __init__(self, runner_cfg, cfg) -> None:
        self.runner_cfg = runner_cfg
        self.cfg = cfg

    def run(self) -> None:
        infer_cfg = dict(self.runner_cfg.get("infer", {}))
        preprocess_cfg = infer_cfg.get("preprocess") or getattr(self.cfg, "preprocess", {})
        post_cfg = infer_cfg.get("postprocess") or getattr(self.cfg, "postprocess", {})
        vis_cfg = infer_cfg.get("visualize") or getattr(self.cfg, "visualize", {})
        runtime_cfg = infer_cfg.get("runtime") or {}

        onnx_path = infer_cfg.get("onnx_path")
        if not onnx_path:
            raise ValueError("onnx_path not set")
        source = infer_cfg.get("source")
        save_dir = Path(infer_cfg.get("save_dir", "runs/onnx_predict"))
        save_dir.mkdir(parents=True, exist_ok=True)

        providers = runtime_cfg.get("providers") or ["CPUExecutionProvider"]
        backend = runtime_cfg.get("backend", "ort")
        input_format = infer_cfg.get("input_format", "auto")
        output_layout = infer_cfg.get("output_layout", "auto")
        print(f"[info] onnx backend={backend} input_format={input_format} output_layout={output_layout}")
        infer = OnnxSegInfer(str(onnx_path), providers=providers, backend=backend, output_layout=output_layout)

        def _is_auto(val) -> bool:
            return val is None or (isinstance(val, str) and val.lower() == "auto")

        if not _is_auto(infer_cfg.get("input_dtype")):
            infer.force_input_dtype = str(infer_cfg.get("input_dtype"))
        if not _is_auto(infer_cfg.get("input_scale")):
            infer.force_input_scale = float(infer_cfg.get("input_scale"))
        if not _is_auto(infer_cfg.get("input_zero_point")):
            infer.force_input_zero_point = float(infer_cfg.get("input_zero_point"))

        print(
            "[info] input_quant dtype_raw=%s dtype=%s scale=%s zero_point=%s forced_dtype=%s forced_scale=%s forced_zp=%s"
            % (
                infer.input_type_raw,
                infer.input_type,
                infer.input_scale,
                infer.input_zero_point,
                infer.force_input_dtype,
                infer.force_input_scale,
                infer.force_input_zero_point,
            )
        )

        conf = float(infer_cfg.get("conf", 0.25))
        iou = float(infer_cfg.get("iou", 0.7))
        road_ids = infer_cfg.get("road_ids")
        if road_ids is None:
            canonical = getattr(self.cfg, "canonical", {})
            class_id = canonical.get("class_id", 0) if isinstance(canonical, dict) else 0
            road_ids = [class_id]
        elif isinstance(road_ids, int):
            road_ids = [road_ids]
        elif isinstance(road_ids, str):
            road_ids = [int(x) for x in road_ids.split(",") if x.strip()]
        max_det = int(infer_cfg.get("max_det", 300))
        topk = int(post_cfg.get("topk", infer_cfg.get("topk", 3000)))

        loader_cfg = infer_cfg.get("data_loader") or getattr(self.cfg, "val_data_loader", None)
        src_path = None
        if source:
            src_path = Path(source)
            paths = list(iter_images(src_path, recursive=bool(infer_cfg.get("recursive", False))))
        elif loader_cfg:
            loader = build_dataloader(loader_cfg)
            dataset = getattr(loader, "dataset", loader)
            paths = get_image_paths_from_dataset(dataset)
        else:
            paths = []
        if not paths:
            print(f"[warn] no images under: {source}")
            return

        sample_num = int(infer_cfg.get("sample_num", 0) or 0)
        sample_seed = int(infer_cfg.get("sample_seed", 0) or 0)
        if sample_num > 0 and len(paths) > sample_num:
            rng = random.Random(sample_seed)
            rng.shuffle(paths)
            paths = paths[:sample_num]

        max_samples = int(vis_cfg.get("max_samples", 0))
        t0 = time.time()
        count = 0

        iter_paths = paths
        if tqdm is not None:
            iter_paths = tqdm(paths, total=len(paths), desc="onnx_predict", ncols=80)

        debug_stats_num = int(infer_cfg.get("debug_input_stats", 3))
        for p in iter_paths:
            if max_samples and count >= max_samples:
                break
            bgr = cv2.imread(str(p))
            if bgr is None:
                print(f"[warn] cannot read: {p}")
                continue

            inp, meta = infer.preprocess(bgr, preprocess_cfg, input_format=input_format)
            if debug_stats_num > 0 and count < debug_stats_num:
                arr = np.asarray(inp)
                stats = (float(arr.min()), float(arr.max()), float(arr.mean()))
                print(f"[debug] input dtype={arr.dtype} shape={arr.shape} min/max/mean={stats}")
            assert meta is not None, "letterbox meta is required for unletterbox"
            assert (meta.in_h, meta.in_w) == (TARGET_H, TARGET_W), "letterbox size mismatch"
            outs = infer.run(inp)
            union_prob = infer.decode_union_prob(
                outs,
                meta=meta,
                conf_thres=conf,
                iou_thres=iou,
                road_ids=road_ids,
                max_det=max_det,
                topk=topk,
            )
            mask01 = postprocess.union_from_prob_map(
                union_prob,
                thr=post_cfg.get("mask_thr", 0.5),
                orig_shape=bgr.shape[:2],
                letterbox_meta=None,
                keep_largest_only=post_cfg.get("keep_largest_only", False),
                min_area=post_cfg.get("min_area", 0),
            )
            prob_orig = union_prob

            rel_subdir = Path(".")
            if src_path is not None and src_path.is_dir():
                rel_subdir = p.relative_to(src_path).parent
            save_visuals(bgr, mask01, save_dir, p.stem, rel_subdir, vis_cfg, prob=prob_orig)
            count += 1
            if count % 50 == 0:
                print(f"[info] processed {count}/{len(paths)}")

        dt = time.time() - t0
        print(f"[done] {count}/{len(paths)} images, total {dt:.2f}s, avg {dt/max(count,1):.4f}s/img")
