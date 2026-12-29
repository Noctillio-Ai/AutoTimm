---
description: Runnable AutoTimm CLI examples for training, evaluating, exporting, and interpreting vision models using YAML configuration files.
---

# CLI Examples

AutoTimm provides a unified command-line interface covering training, evaluation, prediction, model export, and interpretation.

## Unified CLI Subcommands

| Subcommand | Purpose |
|------------|---------|
| `autotimm fit` | Train a model from a YAML config |
| `autotimm validate` | Run validation on a checkpoint |
| `autotimm test` | Run test evaluation on a checkpoint |
| `autotimm predict` | Run batch inference on a dataset |
| `autotimm export-onnx` | Export a `.ckpt` checkpoint to ONNX |
| `autotimm export-jit` | Export a `.ckpt` checkpoint to TorchScript |
| `autotimm interpret` | Generate GradCAM / attribution / ViT attention heatmaps |

You can also invoke any subcommand via `python -m autotimm <subcommand> ...`.

---

## Classification

**Config:** [`examples/cli/classification.yaml`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/cli/classification.yaml)

```yaml
model:
  class_path: autotimm.ImageClassifier
  init_args:
    backbone: resnet18
    num_classes: 10
    metrics: default
    compile_model: auto

data:
  class_path: autotimm.ImageDataModule
  init_args:
    dataset_name: CIFAR10
    data_dir: ./data
    batch_size: 32
    image_size: 224
    image_backend: auto  # Options: auto, pil, opencv
    num_workers: 4

trainer:
  max_epochs: 10
  accelerator: auto
  devices: auto  # Or explicit GPU indices, e.g. [0, 1]
  precision: 32
  fast_dev_run: false
  enable_checkpointing: false
  logger: false
  tuner_config: false
```

```bash
# Train
autotimm fit --config examples/cli/classification.yaml

# Quick 1-batch smoke test
autotimm fit --config examples/cli/classification.yaml --trainer.fast_dev_run true

# Override LR and select explicit GPUs [0, 1]
autotimm fit --config examples/cli/classification.yaml \
    --model.init_args.lr 0.001 \
    --trainer.devices "[0, 1]"
```

---

## CSV Classification

**Config:** [`examples/cli/classification_csv.yaml`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/cli/classification_csv.yaml)

Train from CSV files with explicit custom `MetricConfig` entries, `image_backend`, checkpoint monitoring, and multi-logger tracking (TensorBoard + CSV):

```yaml
model:
  class_path: autotimm.ImageClassifier
  init_args:
    backbone: resnet50
    num_classes: 10
    lr: 1e-3
    compile_model: auto
    # Explicit custom metrics (or use `metrics: default` for Accuracy + macro F1)
    metrics:
      - name: accuracy
        backend: torchmetrics
        metric_class: Accuracy
        params:
          task: multiclass
        stages: [train, val, test]
        prog_bar: true
      - name: f1_macro
        backend: torchmetrics
        metric_class: F1Score
        params:
          task: multiclass
          average: macro
        stages: [val, test]
    logging_config:
      log_learning_rate: true
      log_gradient_norm: true

data:
  class_path: autotimm.ImageDataModule
  init_args:
    train_csv: ./data/train.csv
    val_csv: ./data/val.csv
    test_csv: ./data/test.csv
    image_dir: ./data/images
    image_column: image_path
    label_column: label
    batch_size: 32
    image_size: 224
    num_workers: 4
    transform_backend: torchvision
    image_backend: auto  # Options: auto, pil, opencv

trainer:
  max_epochs: 20
  accelerator: auto
  devices: auto  # Or explicit GPU indices, e.g. [0, 1]
  precision: 32
  enable_checkpointing: true
  checkpoint_monitor: val/accuracy
  checkpoint_mode: max
  logger:
    - backend: tensorboard
      params:
        save_dir: logs/tensorboard
        name: csv_run
    - backend: csv
      params:
        save_dir: logs/csv
  tuner_config: false
```

```bash
autotimm fit --config examples/cli/classification_csv.yaml
autotimm test --config examples/cli/classification_csv.yaml --ckpt_path best.ckpt
```

---

## Object Detection

**Config:** [`examples/cli/detection.yaml`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/cli/detection.yaml)

Supports both 5-stage (`resnet50`) and 4-stage backbones (`convnext_tiny`, `swin_tiny_patch4_window7_224`), `metrics: default`, `image_backend`, and square or rectangular `image_size`:

```yaml
model:
  class_path: autotimm.ObjectDetector
  init_args:
    backbone: resnet50
    num_classes: 80
    detection_arch: fcos
    fpn_channels: 256
    metrics: default
    lr: 0.01
    compile_model: auto

data:
  class_path: autotimm.DetectionDataModule
  init_args:
    data_dir: ./coco
    image_size: 640  # Or rectangular [height, width], e.g. [384, 512]
    image_backend: auto
    batch_size: 8
    num_workers: 4

trainer:
  max_epochs: 50
  accelerator: auto
  devices: auto
  precision: 32
  enable_checkpointing: false
  logger: false
  tuner_config: false
```

```bash
autotimm fit --config examples/cli/detection.yaml
autotimm fit --config examples/cli/detection.yaml --model.init_args.backbone convnext_tiny
```

---

## Semantic Segmentation

**Config:** [`examples/cli/segmentation.yaml`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/cli/segmentation.yaml)

Uses `loss_fn: combined`, `metrics: default`, rectangular `image_size: [384, 512]`, `image_backend: auto`, and `compile_model: auto`:

```yaml
model:
  class_path: autotimm.SemanticSegmentor
  init_args:
    backbone: resnet50
    num_classes: 19
    head_type: deeplabv3plus
    loss_fn: combined
    metrics: default
    lr: 0.01
    compile_model: auto

data:
  class_path: autotimm.SegmentationDataModule
  init_args:
    data_dir: ./cityscapes
    format: cityscapes
    image_size: [384, 512]  # Square int (512) or rectangular [height, width]
    image_backend: auto
    batch_size: 4
    num_workers: 4

trainer:
  max_epochs: 100
  accelerator: auto
  devices: auto
  precision: 32
  enable_checkpointing: false
  logger: false
  tuner_config: false
```

```bash
autotimm fit --config examples/cli/segmentation.yaml
autotimm fit --config examples/cli/segmentation.yaml --model.init_args.head_type fcn
```

---

## Export & Interpretation Subcommands

Export any trained checkpoint to ONNX or TorchScript, or generate interpretation heatmaps directly from the CLI:

```bash
# Export checkpoint to ONNX or TorchScript
autotimm export-onnx --checkpoint best.ckpt --output model.onnx --task-class ImageClassifier
autotimm export-jit  --checkpoint best.ckpt --output model.pt   --task-class ImageClassifier

# Generate GradCAM / GradCAM++ or ViT attention heatmaps
autotimm interpret \
    --checkpoint best.ckpt \
    --image sample.jpg \
    --output-dir ./interpret_out \
    --methods gradcam,gradcampp \
    --task-class ImageClassifier
```

---

## Common Patterns

```bash
# Validate, test, or predict with a checkpoint
autotimm validate --config examples/cli/classification.yaml --ckpt_path best.ckpt
autotimm test     --config examples/cli/classification.yaml --ckpt_path best.ckpt
autotimm predict  --config examples/cli/classification.yaml --ckpt_path best.ckpt

# Override backbone (including HF Hub models), precision, and multi-GPU devices
autotimm fit --config examples/cli/classification.yaml \
    --model.init_args.backbone "hf-hub:timm/convnext_tiny.fb_in22k_ft_in1k" \
    --trainer.precision "bf16-mixed" \
    --trainer.devices "[0, 1]"

# Inspect the full resolved YAML configuration
autotimm fit --config examples/cli/classification.yaml --print_config
```

---

See also: [CLI User Guide](../../user-guide/training/cli.md) | [CLI API Reference](../../api/cli.md)
