# CLI Examples

AutoTimm provides a unified command-line interface covering training, evaluation, prediction, model export, and interpretation:

| Subcommand | Purpose |
|------------|---------|
| `autotimm fit` | Train a model from a YAML config |
| `autotimm validate` | Run validation on a checkpoint |
| `autotimm test` | Run test evaluation on a checkpoint |
| `autotimm predict` | Run batch inference on a dataset |
| `autotimm export-onnx` | Export a `.ckpt` checkpoint to ONNX |
| `autotimm export-jit` | Export a `.ckpt` checkpoint to TorchScript |
| `autotimm interpret` | Generate GradCAM / attribution / attention heatmaps |

You can also invoke the CLI via `python -m autotimm <subcommand> ...`.

## Quick Start

```bash
# Train a classifier on CIFAR-10
autotimm fit --config examples/cli/classification.yaml

# Quick smoke test (1 batch)
autotimm fit --config examples/cli/classification.yaml --trainer.fast_dev_run true

# Override parameters from the command line (including multi-GPU device lists)
autotimm fit --config examples/cli/classification.yaml \
  --model.init_args.lr 0.001 \
  --trainer.max_epochs 20 \
  --trainer.devices "[0, 1]"

# Validate, test, or predict with a trained checkpoint
autotimm validate --config examples/cli/classification.yaml --ckpt_path best.ckpt
autotimm test --config examples/cli/classification.yaml --ckpt_path best.ckpt
autotimm predict --config examples/cli/classification.yaml --ckpt_path best.ckpt

# Export a checkpoint to ONNX or TorchScript
autotimm export-onnx --checkpoint best.ckpt --output model.onnx --task-class ImageClassifier
autotimm export-jit --checkpoint best.ckpt --output model.pt --task-class ImageClassifier

# Generate model interpretation heatmaps
autotimm interpret \
  --checkpoint best.ckpt \
  --image sample.jpg \
  --output-dir ./interpret_out \
  --methods gradcam,gradcampp \
  --task-class ImageClassifier
```

## Example Configs

| Config | Task | Description |
|--------|------|-------------|
| `classification.yaml` | Image Classification | ResNet-18 on CIFAR-10 with `metrics: default` |
| `classification_csv.yaml` | Image Classification (CSV) | ResNet-50 on CSV dataset with custom `MetricConfig` list and loggers |
| `detection.yaml` | Object Detection | FCOS on COCO (supports 5-stage and 4-stage backbones like `convnext_tiny` / `swin_tiny_patch4_window7_224`) |
| `segmentation.yaml` | Semantic Segmentation | DeepLabV3+ on Cityscapes with `loss_fn: combined` and `metrics: default` |

## Key Config Options

- **`metrics: default`** — Automatically registers sensible task metrics (`Accuracy` + macro `F1Score` for classification, COCO `mAP` for detection, `JaccardIndex` IoU for semantic segmentation, mask `mAP` for instance segmentation). Pass a list of `MetricConfig` dicts (as in `classification_csv.yaml`) for custom metrics.
- **`image_backend`** — Choose `"auto"` (default: OpenCV for Albumentations, PIL for torchvision), `"pil"`, or `"opencv"` on any data module.
- **`image_size`** — Accepts either a square integer (`512`) or a rectangular `[height, width]` pair (`[384, 512]`).
- **`compile_model: auto`** — Enables `torch.compile` when supported and skips safely on MPS/Windows.
- **`trainer.devices`** — Use `auto`, an integer count (`2`), or an explicit GPU index list (`[0, 1]`).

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
    image_size: 224
    image_backend: auto

trainer:
  max_epochs: 10
  accelerator: auto
  devices: auto  # Or explicit GPU indices, e.g. [0, 1]
```
