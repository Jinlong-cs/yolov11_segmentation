"""Ultralytics ONNX export runner."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import List, Optional

import types

from ultralytics import YOLO

from ..pipeline.preprocess import TARGET_H, TARGET_W
from ..registry import register


def _resolve_trained_weights(cfg) -> Optional[str]:
    if not hasattr(cfg, "train") or not isinstance(cfg.train, dict):
        return None
    project = cfg.train.get("project", "runs")
    name = cfg.train.get("name", "train")
    weights_dir = Path(project) / name / "weights"
    for cand in ("best.pt", "last.pt"):
        p = weights_dir / cand
        if p.exists():
            return str(p)
    return None


def _patch_segment_forward(model) -> bool:
    try:
        from ultralytics.nn.modules.head import Segment
    except Exception:
        return False

    def Segment_forward(self, x):
        result = []
        for i in range(self.nl):
            result.append(self.cv3[i](x[i]).permute(0, 2, 3, 1).contiguous())  # cls
            result.append(self.cv2[i](x[i]).permute(0, 2, 3, 1).contiguous())  # box
            result.append(self.cv4[i](x[i]).permute(0, 2, 3, 1).contiguous())  # mask coeff
        result.append(self.proto(x[0]).permute(0, 2, 3, 1).contiguous())  # proto
        return result

    def patch_segment(m):
        for _, child in m.named_children():
            if isinstance(child, Segment):
                child.forward = types.MethodType(Segment_forward, child)
            patch_segment(child)

    patch_segment(model)
    return True


def _rename_value_everywhere(m, old: str, new: str) -> None:
    for n in m.graph.node:
        n.input[:] = [new if x == old else x for x in n.input]
        n.output[:] = [new if x == old else x for x in n.output]
    for vi in list(m.graph.input) + list(m.graph.output) + list(m.graph.value_info):
        if vi.name == old:
            vi.name = new
    for init in m.graph.initializer:
        if init.name == old:
            init.name = new


def _rename_onnx_outputs(onnx_path: Path, new_names: List[str]) -> None:
    try:
        import onnx
    except Exception as e:
        print(f"[warn] onnx not installed, skip rename outputs: {e}")
        return
    m = onnx.load(str(onnx_path))
    num_out = len(m.graph.output)
    if num_out != len(new_names):
        raise RuntimeError(
            f"ONNX has {num_out} outputs, but you provided {len(new_names)} names: "
            f"{[o.name for o in m.graph.output]}"
        )
    for i, o in enumerate(m.graph.output):
        old = o.name
        new = new_names[i]
        if old != new:
            _rename_value_everywhere(m, old, new)
    onnx.checker.check_model(m)
    onnx.save(m, str(onnx_path))


@register("ExportOnnxRunner")
class ExportOnnxRunner:
    def __init__(self, runner_cfg, cfg) -> None:
        self.runner_cfg = runner_cfg
        self.cfg = cfg

    def run(self) -> None:
        ultra_cfg = self.runner_cfg.get("ultra", {})
        export_cfg = dict(self.runner_cfg.get("export", {}))

        weights = export_cfg.pop("weights", None)
        if not weights:
            weights = _resolve_trained_weights(self.cfg)
        if not weights:
            weights = ultra_cfg.get("model")
        if not weights:
            raise ValueError("export weights not set")
        print(f"[info] export weights: {weights}")

        imgsz = export_cfg.get("imgsz")
        if imgsz is None and hasattr(self.cfg, "imgsz"):
            imgsz = self.cfg.imgsz
        if imgsz is not None:
            if isinstance(imgsz, int):
                assert imgsz == TARGET_W, "export imgsz int must match target width=640"
            else:
                assert tuple(imgsz) == (TARGET_H, TARGET_W), "export imgsz must be (352, 640)"
        export_cfg["imgsz"] = (TARGET_H, TARGET_W)

        export_raw10 = bool(export_cfg.pop("export_10_outputs", False))
        rename_outputs = bool(export_cfg.pop("rename_outputs", export_raw10))
        export_cfg.pop("bpu_friendly", None)
        export_cfg.setdefault("format", "onnx")
        export_cfg.setdefault("opset", getattr(self.cfg, "opset", 11))
        export_cfg.setdefault("batch", getattr(self.cfg, "batch", 1))
        export_cfg.setdefault("dynamic", False)
        assert export_cfg["batch"] == 1, "export batch must be 1"
        assert export_cfg["dynamic"] is False, "export dynamic must be False"

        out_dir = Path(export_cfg.pop("out_dir", "runs/onnx"))
        out_name = export_cfg.pop("out_name", "model.onnx")
        out_dir.mkdir(parents=True, exist_ok=True)

        model = YOLO(weights)
        if export_raw10:
            nn_model = getattr(model, "model", None)
            nn_body = getattr(nn_model, "model", nn_model)
            if nn_body is None or not _patch_segment_forward(nn_body):
                raise RuntimeError("Failed to patch Segment.forward for 10-output export. Check ultralytics version.")
        out_path = model.export(**export_cfg)

        if out_path:
            out_path = Path(out_path)
            final_path = out_dir / out_name
            if out_path.resolve() != final_path.resolve():
                shutil.copy2(out_path, final_path)
            print(f"[done] onnx -> {final_path}")
        else:
            print("[warn] export returned empty path")

        if rename_outputs:
            names = [
                "cls_s8", "box_s8", "mc_s8",
                "cls_s16", "box_s16", "mc_s16",
                "cls_s32", "box_s32", "mc_s32",
                "proto",
            ]
            _rename_onnx_outputs(final_path, names)
            print("[ok] renamed outputs -> 10 heads + proto")

        try:
            import onnxruntime as ort
            import numpy as np

            sess = ort.InferenceSession(str(out_dir / out_name), providers=["CPUExecutionProvider"])
            inp = sess.get_inputs()[0]
            shape = inp.shape
            h = int(shape[2]) if isinstance(shape[2], int) else int(getattr(self.cfg, "input_h", 352))
            w = int(shape[3]) if isinstance(shape[3], int) else int(getattr(self.cfg, "input_w", 640))
            assert (h, w) == (TARGET_H, TARGET_W), "exported ONNX input shape mismatch"
            x = np.zeros((1, 3, h, w), dtype=np.float32)
            _ = sess.run(None, {inp.name: x})
            print("[ok] onnxruntime sanity run")
        except Exception as e:
            print(f"[warn] onnxruntime sanity failed: {e}")
