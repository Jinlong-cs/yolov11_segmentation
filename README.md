# YOLOv11 Drivable-Area Segmentation (SegPlus)

Single-config, multi-stage pipeline for drivable-area segmentation using Ultralytics YOLO-seg.

Highlights:
- Single Python config: `configs/SegPlus.py`
- Stage runners: train, predict, export onnx, save calib, float/quant onnx, consistency, SAM2 pseudo labels
- Unified preprocess/postprocess for Ultralytics + ONNX

## Setup
```bash
python3.10 -m venv .venv
source .venv/bin/activate
python3.10 -m pip install -r requirements.txt
```

## Configure datasets
Ensure unified datasets exist under the configured root (default: `/mnt/sznas/yzf/Segmentation`):
- `BDD100K/` and `Cityscapes/` with `images/`, `labels/`, `lists/`
- `lists/train_list.txt` and `lists/val_list.txt` must be present for both datasets

## run commands
```bash
# 1) Train
bash ./train.sh

# After train: PTQ pipeline (all outputs under ./ptq_result/)
# - float/quant predictions saved under ./ptq_result/vis/float_pred and ./ptq_result/vis/quant_pred
bash ./export_onnx.sh
bash ./save_calib.sh
bash ./predict_floatonnx.sh
bash ./predict_quantonnx.sh
bash ./quant_consistency.sh
bash ./bin_compile.sh

# 2) Export ONNX
python3.10 tools/run.py --stage export_onnx -c configs/SegPlus.py

# 3) Save calibration data
python3.10 tools/run.py --stage save_calib_data -c configs/SegPlus.py

# 4) Float ONNX predict
python3.10 tools/run.py --stage float_onnx_predict -c configs/SegPlus.py

# 5) Quant ONNX predict
python3.10 tools/run.py --stage quant_onnx_predict -c configs/SegPlus.py

# 6) Float vs quant consistency
python3.10 tools/run.py --stage quant_consistency -c configs/SegPlus.py

# 7) SAM2 pseudo labels (optional)
python3.10 tools/run.py --stage generate_pseudo_labels -c configs/SegPlus.py
```

### ONNX export/output notes
- Default export is **10-output** (3 heads x 3 tensors + proto). Set `export_onnx.export_10_outputs=False` for Ultralytics 2-output (pred, proto).
- Float/quant ONNX runners support 1/2/10 outputs and use the same preprocess/postprocess as training.
- If `SOURCE` is empty, ONNX predict/consistency will sample from the val dataloader (`sample_num`/`sample_seed` in config).
- ONNX export weights default to trained `runs/.../weights/best.pt` (fallback to `last.pt`), otherwise use `ultra.model`. Override with `WEIGHTS=...`.

### PTQ calibration (RDK X5, NV12 input)
- PTQ config: `configs/ptq_config/config.yaml` (NV12 runtime, RGB calibration)
- Calibration data output:
  - data tensors: `ptq_result/calib_nv12/` (float32 `.rgb` files, NCHW)
  - list: `ptq_result/calib_nv12/calib_list.txt`
- Compile (run inside Horizon toolchain env):
  ```bash
  bash ./bin_compile.sh
  ```

## Deployment (RDK X5)
Python deploy (NV12 input):
```bash
python tools/deploy/Ultralytics_YOLO_Seg_YUV420SP.py \
  --model /path/to/model.bin \
  --src /path/to/images \
  --out ./deploy_out
```

ROS2 node (set parameters on launch):
```bash
ros2 run your_pkg segment_node \
  --ros-args \
  -p model_path:=/path/to/model.bin \
  -p image_topic:=/camera/camera/infra1/image_rect_raw
```

C++ deploy:
```bash
cd Deployment/cpp
mkdir -p build && cd build
cmake .. && make -j
./drivable_infer --model /path/to/model.bin --src /path/to/images --out ./deploy_out
```

## Config overrides
Use `--opts` for lightweight overrides:
```bash
python3.10 tools/run.py --stage train -c configs/SegPlus.py --opts train.epochs=50 device="0"
python3.10 tools/run.py --stage predict -c configs/SegPlus.py --opts predict.source="/path/to/images"
```


## upload
```
rclone sync /mnt/sznas/yzf/stereo_data/DStereoH/ backblaze:vastai-yzf/stereo_data/DStereoH/ \
  --transfers=32 \
  --checkers=32 \
  --buffer-size=32M \
  --fast-list \
  --multi-thread-streams=32 \
  --progress --stats=5s --stats-one-line
```

## download
```
rclone sync backblaze:vastai-yzf/stereo_data/SceneFlow/ /mnt/sznas/yzf/stereo_data/SceneFlow/ \
  --transfers=32 \
  --checkers=32 \
  --buffer-size=32M \
  --fast-list \
  --multi-thread-streams=32 \
  --progress --stats=5s --stats-one-line
```
