---
description: Train, validate, test, and predict AutoTimm computer vision models from the command line using YAML configs and AutoTimmCLI.
---

# Command-Line Interface (CLI)

AutoTimm provides a unified command-line interface built on [LightningCLI](https://lightning.ai/docs/pytorch/stable/cli/lightning_cli.html) with integrated export and interpretation subcommands. Train, validate, test, predict, export to ONNX/TorchScript, and interpret models directly from `autotimm`.

## CLI Workflow

```mermaid
graph LR
    A[<b>YAML Config / Checkpoint</b>] --> B[<b>autotimm</b><br/>CLI]
    B --> C{Subcommand}
    C --> D[fit / validate / test / predict]
    C --> E[export-onnx / export-jit]
    C --> F[interpret]

    style A fill:#1565C0,stroke:#0D47A1
    style B fill:#1976D2,stroke:#1565C0
    style C fill:#FF9800,stroke:#F57C00
    style D fill:#4CAF50,stroke:#388E3C
    style E fill:#4CAF50,stroke:#388E3C
    style F fill:#4CAF50,stroke:#388E3C
```

## Installation

The CLI is available after installing AutoTimm. The only additional dependency is `jsonargparse`, which is included automatically:

```bash
pip install autotimm
```

## Quick Start

### 1. Create a Config File

```yaml title="config.yaml"
model:
  class_path: autotimm.ImageClassifier
  init_args:
    backbone: resnet18
    num_classes: 10

data:
  class_path: autotimm.ImageDataModule
  init_args:
    dataset_name: CIFAR10
    data_dir: ./data
    batch_size: 32
    image_size: 224
    num_workers: 4

trainer:
  max_epochs: 10
  accelerator: auto
  devices: auto
  precision: 32
```

### 2. Train

```bash
autotimm fit --config config.yaml
```

Or using the Python module:

```bash
python -m autotimm fit --config config.yaml
```

### 3. Override Parameters

Any config value can be overridden from the command line:

```bash
autotimm fit --config config.yaml \
    --model.init_args.lr 0.001 \
    --trainer.max_epochs 20 \
    --trainer.precision "bf16-mixed"
```

## Subcommands

| Subcommand | Description |
|------------|-------------|
| `fit` | Train the model (with optional auto-tuning) |
| `validate` | Run one validation epoch |
| `test` | Run one test epoch |
| `predict` | Run inference |
| `export-onnx` | Export a checkpoint to ONNX (`.onnx`) with embedded metadata |
| `export-jit` | Export a checkpoint to TorchScript (`.pt`) with embedded metadata |
| `interpret` | Run interpretation methods (classification, detection, segmentation) |

### Training

```bash
autotimm fit --config config.yaml
```

### Validation & Testing

```bash
autotimm validate --config config.yaml --ckpt_path path/to/checkpoint.ckpt
autotimm test --config config.yaml --ckpt_path path/to/checkpoint.ckpt
```

### Prediction

```bash
autotimm predict --config config.yaml --ckpt_path path/to/checkpoint.ckpt
```

### Export to ONNX & TorchScript

```bash
# Export to ONNX (explicit --input-size overrides hparams/defaults)
autotimm export-onnx \
    --checkpoint logs/run_1/checkpoints/best.ckpt \
    --output model.onnx \
    --task-class ImageClassifier \
    --input-size 224

# Export to TorchScript
autotimm export-jit \
    --checkpoint logs/run_1/checkpoints/best.ckpt \
    --output model.pt \
    --task-class ImageClassifier \
    --input-size 224
```

### Model Interpretation

```bash
autotimm interpret \
    --checkpoint logs/run_1/checkpoints/best.ckpt \
    --image test_image.jpg \
    --methods gradcam,gradcampp,integrated_gradients \
    --output-dir ./interpretations \
    --task-class ImageClassifier
```

`autotimm interpret` supports classification (`ImageClassifier`), detection (`ObjectDetector`, `YOLOXDetector`, `InstanceSegmentor` via `gradcam`/`gradcampp`), and semantic segmentation (`SemanticSegmentor` via `gradcam`/`gradcampp`). Outputs JSON to stdout with heatmap file paths and predicted class.

## Getting Help

```bash
# Show available subcommands
autotimm --help

# Show all options for training
autotimm fit --help

# Print the resolved config (useful for debugging)
autotimm fit --config config.yaml --print_config
```

## Config File Structure

A config file has three main sections: `model`, `data`, and `trainer`.

### Model Section

Specify the task class and its arguments:

```yaml
model:
  class_path: autotimm.ImageClassifier  # or ObjectDetector, SemanticSegmentor, etc.
  init_args:
    backbone: resnet50
    num_classes: 10
    lr: 0.001
```

**Available task classes:**

| Class Path | Task |
|------------|------|
| `autotimm.ImageClassifier` | Image classification (single & multi-label) |
| `autotimm.ObjectDetector` | FCOS-style object detection |
| `autotimm.YOLOXDetector` | Official YOLOX object detection |
| `autotimm.SemanticSegmentor` | Semantic segmentation |
| `autotimm.InstanceSegmentor` | Instance segmentation |

### Data Section

Specify the data module and its arguments:

```yaml
data:
  class_path: autotimm.ImageDataModule  # or DetectionDataModule, etc.
  init_args:
    data_dir: ./data
    batch_size: 32
    image_size: 224
```

**Available data modules:**

| Class Path | Task |
|------------|------|
| `autotimm.ImageDataModule` | Image classification |
| `autotimm.MultiLabelImageDataModule` | Multi-label classification |
| `autotimm.DetectionDataModule` | Object detection |
| `autotimm.SegmentationDataModule` | Semantic segmentation |
| `autotimm.InstanceSegmentationDataModule` | Instance segmentation |

### Trainer Section

All `AutoTrainer` parameters are available, including integer device lists such as `devices: [0, 1]`:

```yaml
trainer:
  max_epochs: 10
  accelerator: auto
  devices: [0, 1]         # or "auto", 1, 2, etc.
  precision: 32
  seed: 42
  deterministic: true
  tuner_config: false
  enable_checkpointing: true
  logger: false
  fast_dev_run: false
```

## Task-Specific Examples

### Image Classification

```yaml title="classification.yaml"
model:
  class_path: autotimm.ImageClassifier
  init_args:
    backbone: efficientnet_b0
    num_classes: 10
    lr: 0.001

data:
  class_path: autotimm.ImageDataModule
  init_args:
    dataset_name: CIFAR10
    data_dir: ./data
    batch_size: 64
    image_size: 224
    num_workers: 4

trainer:
  max_epochs: 20
  accelerator: auto
  tuner_config: false
```

### Object Detection

```yaml title="detection.yaml"
model:
  class_path: autotimm.ObjectDetector
  init_args:
    backbone: resnet50
    num_classes: 80
    detection_arch: fcos
    fpn_channels: 256
    lr: 0.01

data:
  class_path: autotimm.DetectionDataModule
  init_args:
    data_dir: ./coco
    image_size: 640
    batch_size: 8

trainer:
  max_epochs: 50
  accelerator: auto
  precision: "16-mixed"
```

### Semantic Segmentation

```yaml title="segmentation.yaml"
model:
  class_path: autotimm.SemanticSegmentor
  init_args:
    backbone: resnet50
    num_classes: 19
    head_type: deeplabv3plus
    lr: 0.01

data:
  class_path: autotimm.SegmentationDataModule
  init_args:
    data_dir: ./cityscapes
    format: cityscapes
    image_size: 512
    batch_size: 4

trainer:
  max_epochs: 100
  accelerator: auto
```

## Tips

### Quick Smoke Test

Use `fast_dev_run` to verify your config works before a full training run:

```bash
autotimm fit --config config.yaml --trainer.fast_dev_run true
```

### Disable Auto-Tuning

AutoTrainer enables auto-tuning by default. Disable it in the config or from the CLI:

```bash
autotimm fit --config config.yaml --trainer.tuner_config false
```

### Use HuggingFace Hub Models

Specify HF Hub models in the backbone field:

```yaml
model:
  class_path: autotimm.ImageClassifier
  init_args:
    backbone: "hf-hub:timm/convnext_base.fb_in22k_ft_in1k"
    num_classes: 100
```

### Combine Multiple Configs

LightningCLI supports multiple `--config` flags for composing configs:

```bash
autotimm fit --config base.yaml --config overrides.yaml
```

## Standalone Module Invocation

The `export-onnx`, `export-jit`, and `interpret` subcommands of `autotimm` can also be invoked directly as Python modules with identical flags:

```bash
# Equivalent to: autotimm export-onnx ...
python -m autotimm.export.export_onnx \
    --checkpoint logs/run_1/checkpoints/best.ckpt \
    --output model.onnx \
    --task-class ImageClassifier

# Equivalent to: autotimm export-jit ...
python -m autotimm.export.export_jit \
    --checkpoint logs/run_1/checkpoints/best.ckpt \
    --output model.pt \
    --task-class ImageClassifier

# Equivalent to: autotimm interpret ...
python -m autotimm.cli.interpret_cli \
    --checkpoint logs/run_1/checkpoints/best.ckpt \
    --image test_image.jpg \
    --methods gradcam,gradcampp,integrated_gradients \
    --output-dir ./interpretations \
    --task-class ImageClassifier
```

The exported `.pt` file can be loaded with `autotimm.load_torchscript()` across all supported PyTorch versions (or `torch.jit.load()` on PyTorch < 2.16), and embedded metadata can be read from both `.onnx` and `.pt` exports with `autotimm.load_export_metadata()`. Input size is resolved in order: explicit `--input-size` > model hparams > `224`.

See [CLI API Reference](../../api/cli.md) for full argument details.

---

See also: [AutoTrainer API](../../api/trainer.md) | [CLI API Reference](../../api/cli.md) | [Export API](../../api/export.md) | [Example Configs](https://github.com/Noctillio-Ai/AutoTimm/tree/main/examples/cli)
