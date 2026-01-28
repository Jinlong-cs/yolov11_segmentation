#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import logging
import os
from pathlib import Path
from time import time

import cv2
import numpy as np

# RDK X5 runtime
from hobot_dnn import pyeasy_dnn as dnn

TARGET_W = 640
TARGET_H = 352
NV12_H = TARGET_H * 3 // 2

# Hardcoded runtime flags
SAVE_FLAG = False
PRINT_FLAG = True

# Bottom-band hysteresis fill to reduce holes
HYSTERESIS_ENABLE = True
# BOTTOM_BAND_START = 0.7  # 从画面高度的 70% 处开始到底部作为填补区域
# LOW_THRES_RATIO = 0.5   # 填补空洞时使用的低阈值比例
# HYSTERESIS_KERNEL = (15, 5)
# HYSTERESIS_MAX_MASK_RATIO = 0.45  # mask 占比高于该值则跳过填补

# Hardcoded model params
CLASSES_NUM = 1
REG = 16
MC = 32
STRIDES = (8, 16, 32)
SCORE_THRES = 0.25 # 提供
NMS_THRES = 0.7 # 降低NMS_THRES可以压时间
MASK_THRES = 0.35 
TOPK = 3000 # 降低topk可提升速度
ROAD_IDS = (0,)
ALPHA = 0.45

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def list_images(src: Path):
    if src.is_file():
        return [src]
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    imgs = []
    for p in sorted(src.rglob("*")):
        if p.suffix.lower() in exts:
            imgs.append(p)
    return imgs


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def iou_xyxy(a, b):
    # a: (4,), b: (N,4)
    x1 = np.maximum(a[0], b[:, 0])
    y1 = np.maximum(a[1], b[:, 1])
    x2 = np.minimum(a[2], b[:, 2])
    y2 = np.minimum(a[3], b[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, a[2] - a[0]) * np.maximum(0.0, a[3] - a[1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    return inter / (area_a + area_b - inter + 1e-9)


def nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thres: float, max_det: int):
    if boxes.size == 0:
        return np.zeros((0,), dtype=np.int32)

    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0 and len(keep) < max_det:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        ious = iou_xyxy(boxes[i], boxes[rest])
        order = rest[ious <= iou_thres]
    return np.array(keep, dtype=np.int32)


def bgr_to_nv12_flat(bgr: np.ndarray) -> np.ndarray:
    # Convert BGR (H,W,3) to NV12 buffer (flattened uint8).
    h, w = bgr.shape[:2]
    yuv_i420 = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)  # shape: (h*3/2, w)
    y = yuv_i420[0:h, :]
    u = yuv_i420[h:h + h // 4, :].reshape(h // 2, w // 2)
    v = yuv_i420[h + h // 4:h + h // 2, :].reshape(h // 2, w // 2)

    uv = np.empty((h // 2, w), dtype=np.uint8)
    uv[:, 0::2] = u
    uv[:, 1::2] = v

    nv12 = np.vstack([y, uv])  # (h*3/2, w)
    return np.ascontiguousarray(nv12).reshape(-1)

def nv12_flat_to_bgr(nv12: np.ndarray, w: int, h: int) -> np.ndarray:
    flat = np.asarray(nv12).reshape(-1)
    expected = h * w * 3 // 2
    if flat.size != expected:
        raise ValueError(f"nv12 size mismatch: {flat.size} vs {expected}")
    nv12_hw = flat.reshape((h * 3 // 2, w))
    return cv2.cvtColor(nv12_hw, cv2.COLOR_YUV2BGR_NV12)

class YoloSegBinaryYUV420SP:
    def __init__(
        self,
        model_path: str,
        classes_num: int = 1,
        reg: int = 16,
        mc: int = 32,
        strides=(8, 16, 32),
        score_thres: float = 0.25,
        nms_thres: float = 0.7,
        mask_thres: float = 0.35,
        topk: int = 3000,
        road_ids=(0,),
    ):
        self.model_path = model_path

        # load bin model
        self.quantize_model = dnn.load(model_path)

        # params
        self.CLASSES_NUM = int(classes_num)
        self.REG = int(reg)
        self.MC = int(mc)
        self.strides = list(strides)

        self.SCORE_THRES = float(score_thres)
        self.NMS_THRES = float(nms_thres)
        self.MASK_THRES = float(mask_thres)
        self.TOPK = int(topk)
        self.road_ids = set(int(x) for x in road_ids)

        # raw-logit threshold: sigmoid(logit) >= SCORE_THRES
        self.CONF_THRES_RAW = -np.log(1.0 / self.SCORE_THRES - 1.0)

        # input size (NV12 bin keeps NCHW shape in metadata)
        in_shape = self.quantize_model[0].inputs[0].properties.shape
        self.input_H, self.input_W = int(in_shape[2]), int(in_shape[3])
        assert (self.input_H, self.input_W) == (TARGET_H, TARGET_W), (
            f"model input must be {TARGET_H}x{TARGET_W}, got {self.input_H}x{self.input_W}"
        )

        # outputs mapping
        self.out_names = [o.name for o in self.quantize_model[0].outputs]
        self.out_map = {n: i for i, n in enumerate(self.out_names)}

        # DFL weights
        self.weights = np.arange(self.REG, dtype=np.float32)[None, None, :]

        # grids for each stride
        self.grids = []
        for stride in self.strides:
            gh, gw = self.input_H // stride, self.input_W // stride
            xs = (np.arange(gw, dtype=np.float32) + 0.5)
            ys = (np.arange(gh, dtype=np.float32) + 0.5)
            xv, yv = np.meshgrid(xs, ys)
            grid = np.stack([xv.reshape(-1), yv.reshape(-1)], axis=1)  # (N,2) x,y
            self.grids.append(grid)


    def c2numpy(self, outputs):
        return [o.buffer for o in outputs]

    # preprocess
    def letterbox_bgr(self, bgr: np.ndarray):
        """
        Letterbox to (input_H,input_W) with padding=127, return meta for inverse mapping.
        """
        oh, ow = bgr.shape[:2]
        in_h, in_w = self.input_H, self.input_W
        r = min(in_w / ow, in_h / oh)
        new_w, new_h = int(ow * r), int(oh * r)
        resized = cv2.resize(bgr, (new_w, new_h))

        pad_w = in_w - new_w
        pad_h = in_h - new_h
        left = pad_w // 2
        top = pad_h // 2
        right = pad_w - left
        bottom = pad_h - top

        canvas = cv2.copyMakeBorder(
            resized,
            top,
            bottom,
            left,
            right,
            cv2.BORDER_CONSTANT,
            value=[127, 127, 127],
        )

        meta = {
            "orig_h": oh, "orig_w": ow,
            "in_h": in_h, "in_w": in_w,
            "new_h": new_h, "new_w": new_w,
            "pad_top": top, "pad_left": left,
            "scale": r,
        }
        return canvas, meta

    def preprocess_yuv420sp(self, bgr: np.ndarray):
        lb, meta = self.letterbox_bgr(bgr)
        nv12_flat = bgr_to_nv12_flat(lb)
        expected = self.input_H * self.input_W * 3 // 2
        assert nv12_flat.size == expected, f"nv12 size mismatch: {nv12_flat.size} vs {expected}"
        return nv12_flat, meta

    def forward(self, nv12_flat: np.ndarray):
        nv12_flat = np.ascontiguousarray(nv12_flat)
        return self.quantize_model[0].forward([nv12_flat])

    def _get10(self, outs_np):
        labels = ["cls_s8", "box_s8", "mc_s8",
                  "cls_s16", "box_s16", "mc_s16",
                  "cls_s32", "box_s32", "mc_s32",
                  "proto"]
        if all(k in self.out_map for k in labels):
            return [outs_np[self.out_map[k]] for k in labels]
        if len(outs_np) != 10:
            raise RuntimeError(f"Expect 10 outputs, got {len(outs_np)}: {self.out_names}")
        return outs_np

    def cleanup_mask(self, mask01: np.ndarray) -> np.ndarray:
        # 1) morphological close
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3))
        m = cv2.morphologyEx(mask01, cv2.MORPH_CLOSE, k, iterations=1)

        # 2) fill small holes
        inv = (m == 0).astype(np.uint8)  # 1 black area
        h, w = inv.shape
        ff = inv.copy()
        flood_mask = np.zeros((h + 2, w + 2), np.uint8)

        # flood fill from 4 corners
        corners = [(0,0), (w-1,0), (0,h-1), (w-1,h-1)]
        for x, y in corners:
            if ff[y, x] == 1:
                cv2.floodFill(ff, flood_mask, (x, y), 0)

        holes = (ff == 1).astype(np.uint8)
        if holes.sum() == 0:
            return m

        # connected components to filter small holes
        num, labels, stats, _ = cv2.connectedComponentsWithStats(holes, connectivity=8)
        max_hole_area = max(50, int(0.0005 * h * w))  # 例如 0.05% 画面；你可再调小/调大
        out = m.copy()
        for i in range(1, num):
            area = stats[i, cv2.CC_STAT_AREA]
            if area <= max_hole_area:
                out[labels == i] = 1
        return out

    # postprocess: union one binary mas
    def postprocess_binary(self, outs_np, meta):
        cls8, box8, mc8, cls16, box16, mc16, cls32, box32, mc32, proto = self._get10(outs_np)

        # remove batch dim
        cls8, box8, mc8 = cls8[0], box8[0], mc8[0]
        cls16, box16, mc16 = cls16[0], box16[0], mc16[0]
        cls32, box32, mc32 = cls32[0], box32[0], mc32[0]
        proto = proto[0]  # (mh,mw,MC)

        heads = [
            (cls8, box8, mc8, self.strides[0], self.grids[0]),
            (cls16, box16, mc16, self.strides[1], self.grids[1]),
            (cls32, box32, mc32, self.strides[2], self.grids[2]),
        ]

        all_boxes = []
        all_scores = []
        all_cids = []
        all_mc = []

        for cls, box, mc, stride, grid in heads:
            # cls: (gh,gw,C), box: (gh,gw,4*REG), mc: (gh,gw,MC)
            gh, gw, C = cls.shape
            cls_flat = cls.reshape(-1, C).astype(np.float32)
            box_flat = box.reshape(-1, 4 * self.REG).astype(np.float32)
            mc_flat = mc.reshape(-1, self.MC).astype(np.float32)

            # raw logit filtering
            max_logit = np.max(cls_flat, axis=1) if C > 1 else cls_flat[:, 0]
            keep = np.flatnonzero(max_logit >= self.CONF_THRES_RAW)
            if keep.size == 0:
                continue

            # topk per head (speed)
            if keep.size > self.TOPK:
                sub = max_logit[keep]
                idx = np.argpartition(sub, -self.TOPK)[-self.TOPK:]
                keep = keep[idx]

            # scores + class ids
            if C > 1:
                cid = np.argmax(cls_flat[keep], axis=1).astype(np.int32)
                score = sigmoid(np.max(cls_flat[keep], axis=1))
            else:
                cid = np.zeros((keep.size,), dtype=np.int32)
                score = sigmoid(cls_flat[keep, 0])

            # filter road ids (for binary drivable class is 0)
            ok = np.array([c in self.road_ids for c in cid], dtype=bool)
            if not np.any(ok):
                continue
            keep2 = keep[ok]
            cid = cid[ok]
            score = score[ok]
            mc_sel = mc_flat[keep2]

            # DFL decode
            dist = box_flat[keep2].reshape(-1, 4, self.REG)
            dist_prob = softmax(dist, axis=2)
            ltrb = np.sum(dist_prob * self.weights, axis=2)  # (N,4)

            g = grid[keep2]  # (N,2) x,y in grid units
            x1y1 = g - ltrb[:, 0:2]
            x2y2 = g + ltrb[:, 2:4]
            xyxy = np.hstack([x1y1, x2y2]) * float(stride)

            # clip to input
            xyxy[:, [0, 2]] = np.clip(xyxy[:, [0, 2]], 0, self.input_W - 1)
            xyxy[:, [1, 3]] = np.clip(xyxy[:, [1, 3]], 0, self.input_H - 1)

            all_boxes.append(xyxy.astype(np.float32))
            all_scores.append(score.astype(np.float32))
            all_cids.append(cid)
            all_mc.append(mc_sel.astype(np.float32))

        if len(all_boxes) == 0:
            prob0 = np.zeros((meta["orig_h"], meta["orig_w"]), dtype=np.float32)
            return (prob0 >= self.MASK_THRES).astype(np.uint8), prob0

        boxes = np.concatenate(all_boxes, axis=0)
        scores = np.concatenate(all_scores, axis=0)
        mcs = np.concatenate(all_mc, axis=0)

        # NMS
        keep_idx = nms_xyxy(boxes, scores, self.NMS_THRES, max_det=300)
        boxes = boxes[keep_idx]
        scores = scores[keep_idx]
        mcs = mcs[keep_idx]

        # union probability on original image
        prob_union = np.zeros((meta["orig_h"], meta["orig_w"]), dtype=np.float32)

        mh, mw, _ = proto.shape
        x_scale_corp = mw / float(self.input_W)
        y_scale_corp = mh / float(self.input_H)
        for xyxy, sc, coeff in zip(boxes, scores, mcs):
            x1, y1, x2, y2 = xyxy.tolist()
            # mask at proto resolution: (mh,mw,MC) dot (MC,) -> (mh,mw)
            mask_logit = np.tensordot(proto, coeff, axes=([2], [0]))  # (mh,mw)
            prob_m = sigmoid(mask_logit)

            # bbox crop at proto resolution (very important to reduce false positives)
            x1p = int(np.floor(x1 * x_scale_corp))
            y1p = int(np.floor(y1 * y_scale_corp))
            x2p = int(np.ceil (x2 * x_scale_corp))
            y2p = int(np.ceil (y2 * y_scale_corp))

            x1p = int(np.clip(x1p, 0, mw))
            y1p = int(np.clip(y1p, 0, mh))
            x2p = int(np.clip(x2p, 0, mw))
            y2p = int(np.clip(y2p, 0, mh))

            if x2p > x1p and y2p > y1p:
                crop = np.zeros_like(prob_m, dtype=np.float32)
                crop[y1p:y2p, x1p:x2p] = prob_m[y1p:y2p, x1p:x2p]
                prob_m = crop

            # upsample to network input
            prob_in = cv2.resize(prob_m, (meta["in_w"], meta["in_h"]), interpolation=cv2.INTER_LINEAR)

            # remove letterbox padding
            x0, y0 = meta["pad_left"], meta["pad_top"]
            x1c, y1c = x0 + meta["new_w"], y0 + meta["new_h"]
            prob_crop = prob_in[y0:y1c, x0:x1c]

            # back to original image size
            prob = cv2.resize(prob_crop, (meta["orig_w"], meta["orig_h"]), interpolation=cv2.INTER_LINEAR)

            # union by max prob
            prob_union = np.maximum(prob_union, prob.astype(np.float32))

        mask01 = (prob_union >= self.MASK_THRES).astype(np.uint8)
        # NOTE: hysteresis bottom-band fill disabled for performance profiling.
        return mask01, prob_union

    def render(self, bgr: np.ndarray, mask01: np.ndarray, alpha: float = 0.45):
        mask_u8 = (mask01 * 255).astype(np.uint8)
        color = np.zeros_like(bgr)
        color[:, :, 1] = mask_u8  # green
        overlay = cv2.addWeighted(bgr, 1.0, color, alpha, 0.0)
        return overlay, mask_u8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', type=str, default='./tinynav/models/yolo11n_seg_drivable_bayese_640x352_nv12.bin')
    ap.add_argument('--src', type=str, default='./test/', help='Path to Load Test Image.')
    ap.add_argument("--out", type=str, default="./infer_result/", help="output folder")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if PRINT_FLAG else logging.WARNING,
        format="[%(levelname)s] %(message)s",
    )
    logger = logging.getLogger("yolo_seg_nv12")

    out_dir = Path(args.out)
    ensure_dir(out_dir)

    model = YoloSegBinaryYUV420SP(
        model_path=args.model,
        classes_num=CLASSES_NUM,
        reg=REG,
        mc=MC,
        strides=STRIDES,
        score_thres=SCORE_THRES,
        nms_thres=NMS_THRES,
        mask_thres=MASK_THRES,
        topk=TOPK,
        road_ids=ROAD_IDS,
    )

    src = Path(args.src)
    imgs = list_images(src)
    if SAVE_FLAG:
        save_mask = save_overlay = save_panel = True
    else:
        save_mask = save_overlay = save_panel = False

    debug_save_n = 3 if PRINT_FLAG else 0
    for idx, p in enumerate(imgs):
        bgr = cv2.imread(str(p))

        t0 = time()
        nv12_flat, meta = model.preprocess_yuv420sp(bgr)
        outs = model.c2numpy(model.forward(nv12_flat))
        mask01, prob = model.postprocess_binary(outs, meta)
        overlay, mask_u8 = model.render(bgr, mask01, alpha=ALPHA)
        dt = (time() - t0) * 1000.0
        if idx < debug_save_n:
            inp_stats = (float(nv12_flat.min()), float(nv12_flat.max()), float(nv12_flat.mean()))
            prob_stats = (float(prob.min()), float(prob.max()), float(prob.mean()))
            mask_ratio = float(mask01.mean())
            logger.debug(
                f"[debug] nv12(len={nv12_flat.size}) min/max/mean={inp_stats} "
                f"prob(min/max/mean)={prob_stats} mask_ratio={mask_ratio:.6f}"
            )
            for i, out in enumerate(outs):
                arr = np.asarray(out)
                logger.debug(
                    f"[debug] out[{i}] shape={arr.shape} "
                    f"min/max/mean=({float(arr.min()):.4f},{float(arr.max()):.4f},{float(arr.mean()):.4f})"
                )
            try:
                nv12_bgr = nv12_flat_to_bgr(nv12_flat, model.input_W, model.input_H)
                cv2.imwrite(str(out_dir / f"{p.stem}_nv12_debug.png"), nv12_bgr)
            except Exception as e:
                logger.warning(f"nv12 debug save failed: {e}")

        stem = p.stem
        if save_overlay:
            cv2.imwrite(str(out_dir / f"{stem}_overlay.jpg"), overlay)
        if save_mask:
            cv2.imwrite(str(out_dir / f"{stem}_mask.png"), mask_u8)
        if save_panel:
            mask_vis = cv2.cvtColor(mask_u8, cv2.COLOR_GRAY2BGR)
            panel = np.hstack([bgr, mask_vis, overlay])
            cv2.imwrite(str(out_dir / f"{stem}_panel.jpg"), panel)
        if PRINT_FLAG:
            logger.debug(f"[OK] {p.name}  time={dt:.2f}ms  mask_pixels={int(mask01.sum())}")

if __name__ == "__main__":
    main()
