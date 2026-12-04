# YOLOv8-OBB for FINN

Standalone PyTorch implementation of **YOLOv8 Oriented Bounding Box (OBB)** detection, with quantization-aware training (Brevitas), QONNX export, and FINN compilation / deployment scripts for AMD Alveo FPGAs.

The model follows the Ultralytics YOLOv8-OBB architecture and loss but **does not depend on the `ultralytics` package**. Ultralytics pretrained OBB weights can be loaded directly.

---

## Contents

- [Features](#features)
- [Setup](#setup)
- [Data](#data)
- [Training (float)](#training-float)
- [Quantization-aware training (QAT)](#quantization-aware-training-qat)
- [Validation and prediction](#validation-and-prediction)
- [Export to QONNX](#export-to-qonnx)
- [FINN compilation](#finn-compilation)
- [FPGA inference and evaluation](#fpga-inference-and-evaluation)
- [Project layout](#project-layout)
- [Acknowledgements](#acknowledgements)

---

## Features

- **Training & validation**: OBB detection with v8 loss, TAL assigner, ProbIoU, optional EMA and a hyperparameter YAML.
- **Model scales**: n / s / m / l / x via the `scale` key in the model YAML
- **QAT**: Brevitas quantization with common (shared) activation quantizers. Nine weight/activation bit-width configs are included.
- **QONNX export**: FINN-friendly graph with 6 raw outputs (box and angle per scale).
- **FINN**: build flows for FINN+ and FINN dev, PYNQ/XRT host code for inference, throughput tests and on-board mAP evaluation.

---

## Setup

Python dependencies (from the project root):

```bash
pip install -r requirements.txt
```

`requirements.txt` pins `torch==2.4.1`, `torchvision==0.19.1`, `numpy==1.26.4`, `brevitas==0.12.1`, `qonnx==0.4.0`, `onnxscript==0.6.2`, plus `opencv-python-headless`, `PyYAML`, `tqdm`, `Pillow` and `ruff`. The same environment is used for float training, QAT and export.

The FINN scripts need additional tooling that is **not** in `requirements.txt`:

| Step | Requires |
|------|----------|
| Compilation, FINN+ flow (`finn_scripts/compilation/FINN+/`) | **This [FINN+ fork](https://github.com/surajkarki66/finn-plus)** with Vivado/Vitis (upstream FINN is not supported for this flow) |
| Compilation, FINN dev flow (`finn_scripts/compilation/FINN_DEV/`) | A [FINN](https://github.com/Xilinx/finn) `dev` installation with Vivado/Vitis |
| FPGA inference / evaluation (`finn_scripts/inference/`, `finn_scripts/evaluation/`) | Xilinx XRT with the `pyxrt` Python bindings on the Alveo host, plus `pip install bitstring` |

---

## Data

- **Label format**: one `.txt` per image, one object per line: `class_id x1 y1 x2 y2 x3 y3 x4 y4` (four corners, normalized to 0–1). Same as [Ultralytics OBB](https://docs.ultralytics.com/datasets/obb/).
- **Layout**: `images/` and `labels/` directories with matching sub-folders. Paths and classes are defined in a **data YAML**.
- **Details**: see [data/README.md](data/README.md).

Example `data.yaml`:

```yaml
path: /path/to/dataset
train: images/train
val: images/val
nc: 15
names: {0: class0, 1: class1, ...}
```

---

## Training (float)

```bash
python train.py --data data/data.yaml --weights pretrained/yolov8n-obb.pt --epochs 300 --batch 64 --imgsz 416
```

| Option | Default | Description |
|--------|---------|-------------|
| `--cfg` | `configs/models/yolov8-obb.yaml` | Model config. Scale is set by the top-level `scale:` key. |
| `--data` | *(required)* | Data YAML. |
| `--weights` | `""` | Initial weights (Ultralytics checkpoint `ckpt["model"]` or raw state dict). |
| `--epochs` | `300` |Number of epochs |
| `--batch` | `32` |Batch size |
| `--imgsz` | `416` |Image size |
| `--device` | auto | e.g. `cuda:0` or `cpu`. CUDA if available. |
| `--workers` | `4` |Number of workers |
| `--hyp` | `configs/hyp/hyp.yaml` | Hyperparameters (lr, loss gains, warmup, …). |
| `--freeze` | none | Freeze first *n* layers (`10`) or listed indices (`0,1,2`). DFL is always frozen. |
| `--no-ema` | off | Disable EMA. |
| `--fresh-ema` | off | Do not load EMA from the checkpoint. Start EMA from the current model. |
| `--train-quant-scales` | off | QAT only: train activation quantizer scales. |
| `--project` / `--name` | `runs/yolov8-obb` / `train` | Output goes to `<project>/<name>/` (`best.pt`, `last.pt`). |

Pretrained Ultralytics OBB weights: see [pretrained/README.md](pretrained/README.md) (e.g. [yolov8n-obb.pt](https://github.com/ultralytics/assets/releases/download/v8.1.0/yolov8n-obb.pt)).

---

## Quantization-aware training (QAT)

Use a quantized model config instead of the float one.

```bash
python train.py --cfg configs/models/quant/quantyolov8_obb_4w4a_common_act.yaml \
  --data data/data.yaml --weights runs/yolov8-obb/train/best.pt \
  --epochs 300 --batch 32 --imgsz 416 --train-quant-scales --project runs/yolov8-obb-quant-4w4a
```

Starting from float weights (`--weights`) is optional but recommended.

Available configs in `configs/models/quant/` (`quantyolov8_obb_<W>w<A>a_common_act.yaml`, W = weight bits, A = activation bits):

| 2w2a | 2w4a | 3w5a | 4w2a | 4w4a | 6w4a | 6w6a | 8w3a | 8w8a |
|------|------|------|------|------|------|------|------|------|

Use the same `--cfg` for `val.py`, `predict.py` and `export.py` as you used for training.

> The `nc` in the model YAML is overridden by the dataset's `nc`. You do not need to edit configs per dataset.

---

## Validation and prediction

### PyTorch checkpoints

```bash
python val.py --weights runs/yolov8-obb/train/best.pt --cfg configs/models/yolov8-obb.yaml --data data/data.yaml --imgsz 416 --save-json
```

Reports Precision, Recall, mAP50 and mAP50-95 (ProbIoU matching). Options: `--batch` (8), `--imgsz` (416), `--conf` (0.25), `--iou` (0.45), `--project`/`--name` (`runs/yolov8-obb`/`test`), `--save-json`. For low-bit quantized models a lower `--conf` (e.g. `0.01`) usually gives a more representative mAP.

```bash
python predict.py --weights runs/yolov8-obb/train/best.pt --source path/to/images --data data/data.yaml --save
```

Options: `--cfg`, `--nc` (if not in checkpoint/data), `--imgsz` (416), `--conf`, `--iou`, `--save`, `--show`, `--project`/`--name` (`runs/yolov8-obb`/`predict`).

### Exported QONNX models

```bash
python val_qonnx.py --model runs/yolov8-obb-quant-4w4a/train/exported.onnx --data data/data.yaml --imgsz 416 --split val --save-json
python predict_qonnx.py --model runs/yolov8-obb-quant-4w4a/train/exported.onnx --source path/to/images --nc 1 --imgsz 416 --save
```

`--imgsz` must match the export `--input_shape`. Both scripts use the 6-output post-processing that the FPGA scripts also use, so they are a good reference before going to hardware.

### Batch scripts

`train.sh`, `test.sh` and `export.sh` hold the commands used for the experiments (HPD, DOTA, DIOR-R, Fisheye8K, PMOF, CEPDOF, HABOF, LOAF). Uncomment the line you need.

---

## Export to QONNX

```bash
python export.py --weights runs/yolov8-obb-quant-4w4a/train/best.pt \
  --cfg configs/models/quant/quantyolov8_obb_4w4a_common_act.yaml --nc 1 --input_shape 416 416
```

| Option | Description |
|--------|-------------|
| `--weights` | Quantized checkpoint *(required)*. |
| `--cfg` | Quant config used for training *(required)*. |
| `--nc` | Number of classes *(required)*. |
| `--input_shape H W` | Input size *(required)*, e.g. `416 416`. |
| `--load_ema` | Export the EMA weights from the checkpoint. |
| `--output` | Output path. Default: `exported.onnx` next to the weights file. |

The exported graph has **6 outputs**: box and raw angle logits for each of P3, P4, P5.

---

## FINN compilation

Two build flows are provided, both take the `exported.onnx` from `export.py` and target an Alveo **U250** at 100 MHz (`synth_clk_period_ns: 10`) with `target_fps: 90`. Edit the YAML to change board, clock, FPS or output directory.

### FINN+ (`finn_scripts/compilation/FINN+/`)

> **Requires FINN+ from [github.com/surajkarki66/finn-plus](https://github.com/surajkarki66/finn-plus).** It uses the `finn build` CLI from the FINN+ fork, and the custom steps in this folder depend on that fork.

```bash
cd finn_scripts/compilation/FINN+
cp /path/to/exported.onnx .
./build_finn.sh
```

`build_finn.sh` runs `model_cleanup.py` (→ `exported_cleanup.onnx`) and then `finn build build.yaml exported_cleanup.onnx`. Custom steps (tidy-up, streamlining, HW-layer conversion, SLR floorplan) are in `custom_steps.py`.

### FINN dev (`finn_scripts/compilation/FINN_DEV/`)

```bash
cd finn_scripts/compilation/FINN_DEV
python build_finn.py --config build_config.yaml
```

Both flows produce a bitfile (`.xclbin`, the host scripts default to `finn-accel.xclbin`), estimate reports, a driver and a deployment package. The build's `dataflow_parent.onnx` is needed in the next step to extract output scales.

---

## FPGA inference and evaluation

These scripts run on the Alveo host (XRT + `pyxrt`). Run them from inside their own folder. Each folder ships the minimal `finn`/`qonnx` helpers it needs so no full FINN install is required on the host.

### 1. Extract output dequantization scales

The accelerator outputs integers, the Mul/Add constants that convert them back are stripped from the dataflow graph. Extract them once per build:

```bash
python extract_output_scales.py --model path/to/dataflow_parent.onnx --out-dir .
```

This writes `mul_0..5.npy` / `add_0..5.npy`, read by the scripts below via `--scale-dir`.

### 2. Single-image inference and throughput (`finn_scripts/inference/obb/`)

```bash
cd finn_scripts/inference/obb
python yolov8_obb_inference.py --xclbin finn-accel.xclbin --source data/img.jpg --scale-dir . --nc 1 --imgsz 416 --save
python throughput_test.py --xclbin finn-accel.xclbin --report-dir .
```

`--imgsz` must match the accelerator build. `--input-kernel` / `--output-kernels` override the xclbin kernel names if your build differs from the defaults.

`finn_scripts/inference/detect/` holds the equivalent scripts for a plain (axis-aligned) YOLOv8 detection accelerator.

### 3. mAP evaluation on hardware (`finn_scripts/evaluation/obb/`)

Two stages: collect raw accelerator outputs on the FPGA host, then decode and score them (can run on any machine).

```bash
cd finn_scripts/evaluation/obb
python yolov8-obb_fpga.py --xclbin finn-accel.xclbin --data-dir path/to/images/val --raw-output-dir raw_outputs
python eval_fpga.py --raw-dir raw_outputs --scale-dir . --data path/to/data.yaml --imgsz 416 --save-json
```

`eval_fpga.py` finds labels by mirroring the image path (`images/` → `labels/`). Use `--labels-dir` to point at a flat label folder instead. Default `--conf` is `0.001` for a full mAP sweep. Results go to `runs/yolov8-obb/eval_fpga/`.

---

## Acknowledgements

- **[Ultralytics](https://github.com/ultralytics/ultralytics)**: YOLOv8 architecture, OBB format and reference implementation.
- **[Brevitas](https://github.com/Xilinx/brevitas)**: quantization-aware training and QONNX export.
- **[FINN](https://github.com/Xilinx/finn)** and **[FINN+](https://github.com/surajkarki66/finn-plus)**: dataflow compilers for the FPGA accelerator.
- **[yolo_finn](https://github.com/mdanilow/yolo_finn)**: reference for FINN-oriented YOLO quantization and export.
