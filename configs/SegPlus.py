from pathlib import Path

# =========================
# 0) Global
# =========================
exp_name = "drivable_yolov11_seg"
work_dir = Path(__file__).resolve().parents[1]
runs_dir = work_dir / "runs" / exp_name
ptq_dir = work_dir / "ptq_result"
datasets_dir = Path("/mnt/sznas/yzf/Segmentation")

seed = 0
device = "0"
num_workers = 4
verbose = True
max_steps = 300000
log_freq = 1000
# =========================
# 1) Input / preprocess / postprocess
# =========================
input_w = 640
input_h = 352
imgsz = (input_h, input_w)

batch = 1
opset = 11

preprocess = dict(
    mode="letterbox",
    new_shape=imgsz,
    stride=32,
    auto=False,
    scale_fill=False,
    scale_up=True,
    center=True,
    color="RGB",
    to_float=True,
    normalize="0_1",
    mean=(0.0, 0.0, 0.0),
    std=(1.0, 1.0, 1.0),
)

preprocess_quant_onnx = dict(preprocess)
preprocess_quant_onnx.update(
    to_float=False,
    normalize="none",
)

postprocess = dict(
    union_method="max_prob",
    mask_thr=0.35,
    topk=3000,
    keep_largest_only=False,
    min_area=0,
)

visualize = dict(
    save_mask=True,
    save_overlay=True,
    overlay_alpha=0.45,
    save_panel=True,
    save_prob=False,
    save_prob_png=False,
    max_samples=200,
)

# =========================
# 2) Unified dataset paths
# =========================

canonical = dict(
    yolo_dataset_dir=datasets_dir / "drivable_yolo",
    data_yaml_path=datasets_dir / "drivable_yolo" / "data.yaml",
    class_names=("drivable",),
    class_id=0,
)

list_dir = canonical["yolo_dataset_dir"] / "lists"

# =========================
# 3) Ultralytics model/train
# =========================
ultra = dict(
    model="yolo11n-seg.pt",
    resume=False,
)

train = dict(
    data=str(canonical["data_yaml_path"]),
    imgsz=imgsz,
    epochs=100,
    max_steps=max_steps,
    log_every_n_steps=log_freq,
    val_every_n_steps=log_freq * 5,
    num_gpus=None,
    batch=batch,
    device=device,
    workers=num_workers,
    seed=seed,
    project=str(runs_dir),
    name="train",
    exist_ok=True,
    pretrained=True,
    optimizer="SGD",
    lr0=0.01,
    lrf=0.01,
    momentum=0.937,
    weight_decay=5e-4,
    warmup_epochs=3.0,
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    degrees=0.0,
    translate=0.1,
    scale=0.5,
    shear=0.0,
    perspective=0.0,
    flipud=0.0,
    fliplr=0.5,
    val=True,
    save=True,
    save_period=-1,
    plots=True,
)

wandb = dict(
    enabled=True,
    project="drivable-seg",
    entity=None,
    name=exp_name,
    tags=["yolov11-seg"],
    vis_every_n_steps=log_freq,
    vis_num_samples=3,
    vis_fixed_list=[],
    vis_split="both",
    vis_alpha=0.45,
    vis_sampling="round_robin",
    vis_seed=0,
    vis_shuffle=True,
)

step_checkpoint = dict(
    enabled=True,
    save_every_n_steps=10000,
    save_dir_name="steps_checkpoints",
    save_to_weights_dir=True,
    weights_name_template="float_{step}_iter.pth",
    save_last=True,
    save_best=True,
    best_metric="val/total_loss",
    mode="min",
)

# =========================
# 3.1) Dataloaders (DStereoPlus-like)
# =========================

def _pick_list_path(root: Path, split: str) -> Path:
    candidates = [
        root / "lists" / f"{split}.txt",
        root / f"{split}_list.txt",
        root / "lists" / f"{split}_list.txt",
    ]
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]


bdd_unified = dict(enabled=True, root=datasets_dir / "BDD100K")
city_unified = dict(enabled=True, root=datasets_dir / "Cityscapes")

train_dataset_list = []
val_dataset_list = []

if bdd_unified["enabled"]:
    train_dataset_list.append(
        dict(type="SegListDataset", list_file=str(_pick_list_path(bdd_unified["root"], "train")), root=str(bdd_unified["root"]))
    )
    val_dataset_list.append(
        dict(type="SegListDataset", list_file=str(_pick_list_path(bdd_unified["root"], "val")), root=str(bdd_unified["root"]))
    )

if city_unified["enabled"]:
    train_dataset_list.append(
        dict(type="SegListDataset", list_file=str(_pick_list_path(city_unified["root"], "train")), root=str(city_unified["root"]))
    )
    val_dataset_list.append(
        dict(type="SegListDataset", list_file=str(_pick_list_path(city_unified["root"], "val")), root=str(city_unified["root"]))
    )

if not train_dataset_list:
    train_dataset_list.append(dict(type="SegListDataset", list_file=str(list_dir / "train_list.txt")))
if not val_dataset_list:
    val_dataset_list.append(dict(type="SegListDataset", list_file=str(list_dir / "val_list.txt")))

data_loader = dict(
    type="SimpleDataLoader",
    dataset=dict(type="MultiDataset", dataset_list=train_dataset_list),
    batch_size=batch,
    shuffle=True,
)

val_data_loader = dict(
    type="SimpleDataLoader",
    dataset=dict(type="MultiDataset", dataset_list=val_dataset_list),
    batch_size=batch,
    shuffle=False,
)

# =========================
# 4) Predict (weights)
# =========================
predict = dict(
    weights=None,
    source="/path/to/images_or_video_or_dir",
    conf=0.25,
    iou=0.7,
    max_det=100,
    device=device,
    imgsz=imgsz,
    half=False,
    save=False,
    save_dir=str(runs_dir / "predict"),
)

# =========================
# 5) ONNX export
# =========================
export_onnx = dict(
    weights=None,
    format="onnx",
    opset=opset,
    imgsz=imgsz,
    dynamic=False,
    simplify=False,
    batch=batch,
    half=False,
    int8=False,
    out_dir=str(ptq_dir / "onnx"),
    out_name="model_float.onnx",
    bpu_friendly=False,
    export_10_outputs=True,
    rename_outputs=True,
)

# =========================
# 6) Calibration data
# =========================
calib = dict(
    enabled=True,
    images_dir=str(canonical["yolo_dataset_dir"] / "images" / "train"),
    sample_num=256,
    seed=seed,
    preprocess=preprocess_quant_onnx,
    out_dir=str(ptq_dir / "calib_nv12"),
    data_dir=str(ptq_dir / "calib_nv12"),
    meta_dir=str(ptq_dir / "calib_nv12"),
    out_format="rgb",
    dtype="float32",
    layout="NCHW",
    write_list=True,
    write_meta=False,
    list_name="calib_list.txt",
    list_full_path=True,
    preview_count=3,
)

# =========================
# 7) ONNX inference
# =========================
onnx_runtime = dict(
    backend="ort",
    providers=["CPUExecutionProvider"],
)

quant_onnx_runtime = dict(
    backend="auto",
    providers=onnx_runtime["providers"],
)

float_onnx_predict = dict(
    onnx_path=str(ptq_dir / "onnx" / "model_float.onnx"),
    source=None,
    save_dir=str(ptq_dir / "vis" / "float_pred"),
    preprocess=preprocess_quant_onnx,
    postprocess=postprocess,
    visualize=visualize,
    runtime=onnx_runtime,
    conf=predict["conf"],
    iou=predict["iou"],
    road_ids=[canonical["class_id"]],
    sample_num=50,
    sample_seed=0,
)

quant_onnx_predict = dict(
    onnx_path=str(ptq_dir / "bin_model" / "yolo11n_seg_drivable_bayese_640x352_nv12_quantized_model.onnx"),
    source=None,
    save_dir=str(ptq_dir / "vis" / "quant_pred"),
    preprocess=preprocess,
    postprocess=postprocess,
    visualize=visualize,
    runtime=quant_onnx_runtime,
    conf=predict["conf"],
    iou=predict["iou"],
    road_ids=[canonical["class_id"]],
    input_format="nhwc",
    input_dtype="auto",
    input_scale="auto",
    input_zero_point="auto",
    debug_input_stats=3,
    output_layout="auto",
    sample_num=50,
    sample_seed=0,
)

# =========================
# 8) Float vs quant consistency
# =========================
quant_consistency = dict(
    float_onnx=float_onnx_predict["onnx_path"],
    quant_onnx=quant_onnx_predict["onnx_path"],
    source=None,
    preprocess=preprocess,
    postprocess=postprocess,
    save_dir=str(ptq_dir / "consistency"),
    save_diff=True,
    max_samples=200,
    road_ids=[canonical["class_id"]],
    sample_num=50,
    sample_seed=0,
)

# =========================
# 9) SAM2 pseudo labels
# =========================
sam2 = dict(
    enabled=False,
    sam2_dir=str(work_dir / "third_party" / "SAM2"),
    checkpoint="/path/to/sam2_checkpoint.pt",
    device=device,
    min_area=0.02,
    must_touch_bottom=True,
    bottom_ratio=0.02,
    prefer_score="stability",
)

generate_pseudo_labels = dict(
    source="/path/to/unlabeled_images",
    out_mask_dir=str(datasets_dir / "pseudo_masks"),
    out_label_dir=str(datasets_dir / "pseudo_labels"),
    write_yolo_labels=True,
    preprocess=None,
    sam2=sam2,
    mask_value_mode="0_1",
)

# =========================
# 10) stage -> runner mapping
# =========================
train_runner = dict(
    type="UltralyticsTrainRunner",
    ultra=ultra,
    train=train,
    wandb=wandb,
    step_checkpoint=step_checkpoint,
)

predict_runner = dict(
    type="UltralyticsPredictRunner",
    ultra=ultra,
    predict=predict,
    preprocess=preprocess,
    postprocess=postprocess,
    visualize=visualize,
)

export_onnx_runner = dict(
    type="ExportOnnxRunner",
    ultra=ultra,
    export=export_onnx,
    preprocess=preprocess,
)

save_calib_data_runner = dict(
    type="SaveCalibDataRunner",
    calib=calib,
)

float_onnx_predict_runner = dict(
    type="OnnxPredictRunner",
    infer=float_onnx_predict,
)

quant_onnx_predict_runner = dict(
    type="OnnxPredictRunner",
    infer=quant_onnx_predict,
)

quant_consistency_runner = dict(
    type="FloatQuantConsistencyRunner",
    qc=quant_consistency,
)

generate_pseudo_labels_runner = dict(
    type="SAM2PseudoLabelRunner",
    pl=generate_pseudo_labels,
)
