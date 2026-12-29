---
description: 'API reference for AutoTimmCLI: YAML-config-driven command-line training, validation, testing, and prediction with PyTorch Lightning.'
---

# AutoTimmCLI

YAML-config-driven command-line interface built on LightningCLI.

## AutoTimmCLI

A subclass of `LightningCLI` that uses `AutoTrainer` by default and discovers all AutoTimm task and data module classes automatically.

### API Reference

::: autotimm.cli.AutoTimmCLI
    options:
      show_source: true
      members:
        - __init__

### Usage

```bash
# Train with a YAML config
autotimm fit --config config.yaml

# Or via python module
python -m autotimm fit --config config.yaml

# Override parameters
autotimm fit --config config.yaml --trainer.max_epochs 20

# Export checkpoints directly from the unified CLI
autotimm export-onnx --checkpoint best.ckpt --output model.onnx
autotimm export-jit --checkpoint best.ckpt --output model.pt

# Run model interpretation from the unified CLI
autotimm interpret --checkpoint best.ckpt --image sample.jpg --output-dir ./interpretations

# Show help
autotimm --help
autotimm fit --help
autotimm export-onnx --help
autotimm export-jit --help
autotimm interpret --help
```

### Subcommands

| Subcommand | Description |
|------------|-------------|
| `fit` | Train the model (via `AutoTimmCLI` / `LightningCLI`) |
| `validate` | Run one validation epoch |
| `test` | Run one test epoch |
| `predict` | Run inference |
| `export-onnx` | Export a `.ckpt` checkpoint to ONNX (`.onnx`) with embedded metadata |
| `export-jit` | Export a `.ckpt` checkpoint to TorchScript (`.pt`) with embedded metadata |
| `interpret` | Run explanation methods (GradCAM, Integrated Gradients, etc.) on a checkpoint + image |

---

## main()

Entry point function for the CLI.

::: autotimm.cli.main
    options:
      show_source: true

### Usage

Called automatically when using the `autotimm` command or `python -m autotimm`.

Can also be called programmatically:

```python
from autotimm.cli import main

main()
```

---

## Config File Format

The CLI expects a YAML config with `model`, `data`, and `trainer` sections:

```yaml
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

trainer:
  max_epochs: 10
  accelerator: auto
```

### Supported Model Classes

| Class | Import Path |
|-------|-------------|
| `ImageClassifier` | `autotimm.ImageClassifier` |
| `ObjectDetector` | `autotimm.ObjectDetector` |
| `YOLOXDetector` | `autotimm.YOLOXDetector` |
| `SemanticSegmentor` | `autotimm.SemanticSegmentor` |
| `InstanceSegmentor` | `autotimm.InstanceSegmentor` |

### Supported Data Modules

| Class | Import Path |
|-------|-------------|
| `ImageDataModule` | `autotimm.ImageDataModule` |
| `MultiLabelImageDataModule` | `autotimm.MultiLabelImageDataModule` |
| `DetectionDataModule` | `autotimm.DetectionDataModule` |
| `SegmentationDataModule` | `autotimm.SegmentationDataModule` |
| `InstanceSegmentationDataModule` | `autotimm.InstanceSegmentationDataModule` |

---

## Export & Interpret Subcommands

`autotimm export-onnx`, `autotimm export-jit`, and `autotimm interpret` are built directly into the unified `autotimm` command (and can also be invoked as standalone Python modules):

### `autotimm export-onnx` — ONNX Export

Export a trained checkpoint to ONNX format (with self-describing metadata embedded in `metadata_props`):

```bash
autotimm export-onnx \
    --checkpoint path/to/checkpoint.ckpt \
    --output model.onnx \
    --task-class ImageClassifier \
    --input-size 224 \
    --opset-version 17
```

*(Equivalent module invocation: `python -m autotimm.export.export_onnx ...`)*

| Argument | Required | Default | Description |
|----------|----------|---------|-------------|
| `--checkpoint` | Yes | — | Path to `.ckpt` file |
| `--output` | Yes | — | Output `.onnx` file path |
| `--task-class` | No | `ImageClassifier` | Task class name |
| `--input-size` | No | Auto / `224` | Input image size (auto-detected from hparams) |
| `--opset-version` | No | `17` | ONNX opset version |
| `--simplify` | No | `False` | Simplify ONNX graph using `onnx-simplifier` |
| `--hparams-yaml` | No | `None` | Optional path to `hparams.yaml` |

### `autotimm export-jit` — TorchScript Export

Export a trained checkpoint to TorchScript (JIT) format (with self-describing metadata embedded as an extra file):

```bash
autotimm export-jit \
    --checkpoint path/to/checkpoint.ckpt \
    --output model.pt \
    --task-class ImageClassifier \
    --input-size 224
```

*(Equivalent module invocation: `python -m autotimm.export.export_jit ...`)*

| Argument | Required | Default | Description |
|----------|----------|---------|-------------|
| `--checkpoint` | Yes | — | Path to `.ckpt` file |
| `--output` | Yes | — | Output `.pt` file path |
| `--task-class` | No | `ImageClassifier` | Task class name |
| `--input-size` | No | Auto / `224` | Input image size (auto-detected from hparams) |
| `--method` | No | `trace` | Export method (`trace` or `script`) |
| `--no-optimize` | No | `False` | Disable `torch.jit.optimize_for_inference` |
| `--hparams-yaml` | No | `None` | Optional path to `hparams.yaml` |

See also: [Export API Reference](export.md)

### `autotimm interpret` — Model Interpretation

Run interpretation methods on a trained checkpoint from the command line:

```bash
autotimm interpret \
    --checkpoint path/to/checkpoint.ckpt \
    --image path/to/image.jpg \
    --methods gradcam,gradcampp,integrated_gradients \
    --output-dir ./interpretations \
    --task-class ImageClassifier
```

*(Equivalent module invocation: `python -m autotimm.cli.interpret_cli ...`)*

| Argument | Required | Default | Description |
|----------|----------|---------|-------------|
| `--checkpoint` | Yes | — | Path to `.ckpt` file |
| `--image` | Yes | — | Path to input image |
| `--methods` | No | All 6 methods | Comma-separated method names |
| `--output-dir` | Yes | — | Directory for output heatmap PNGs |
| `--task-class` | No | `ImageClassifier` | Task class name |
| `--hparams-yaml` | No | `None` | Optional path to `hparams.yaml` |

**Output:** JSON to stdout with heatmap file paths, predicted class, and per-method errors.

```json
{
  "results": {"gradcam": "/path/to/gradcam.png", ...},
  "predicted_class": 5,
  "errors": {}
}
```

**Available methods:** `gradcam`, `gradcampp`, `integrated_gradients`, `smoothgrad`, `attention_rollout`, `attention_flow`

---

See also: [CLI User Guide](../user-guide/training/cli.md) | [AutoTrainer](trainer.md) | [Export API](export.md) | [Example Configs](https://github.com/Noctillio-Ai/AutoTimm/tree/main/examples/cli)
