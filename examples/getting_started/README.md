# Getting Started Examples

Start your AutoTimm journey with these fundamental classification examples.

## Examples

- **`classify_cifar10.py`** - Train ResNet-18 on CIFAR-10 with `metrics="default"`, `TransformConfig`, `TunerConfig`, `model.summary()`, and raw-image `model.predict()`
- **`classify_custom_folder.py`** - Train on a custom ImageFolder dataset with Albumentations (`TransformConfig` + `image_backend`), explicit `MetricConfig`/`MetricManager`, and W&B logging
- **`vit_finetuning.py`** - Two-phase Vision Transformer fine-tuning with `BackboneConfig`, `freeze_backbone=True` / `model.unfreeze_backbone()`, and `metrics="default"`

## Quick Start

```bash
# Run the CIFAR-10 quickstart
python examples/getting_started/classify_cifar10.py

# Train on your custom ImageFolder dataset
python examples/getting_started/classify_custom_folder.py

# Two-phase ViT fine-tuning
python examples/getting_started/vit_finetuning.py
```

## What You'll Learn

- Setting up data modules with `TransformConfig` and `image_backend` (`"auto"`, `"pil"`, `"opencv"`)
- Configuring metrics with `metrics="default"` or custom `MetricConfig` / `MetricManager`
- Using portable compilation (`compile_model="auto"`), `model.summary()`, and direct raw-image `model.predict()`
- Two-phase transfer learning with `freeze_backbone` and `unfreeze_backbone()`

## Deprecated Examples

Superseded standalone Albumentations classification scripts (`albumentations_cifar10.py`, `albumentations_custom_folder.py`) have been moved to [`../deprecated/`](../deprecated/).

## Next Steps

After mastering these basics, explore:
- **Computer Vision** (`../computer_vision/`) - Object detection, semantic segmentation, and instance segmentation
- **Data & Training** (`../data_training/`) - CSV datasets, multi-label, balanced sampling, multi-GPU, and hyperparameter tuning
- **CLI** (`../cli/`) - YAML-driven training, export, and interpretation
