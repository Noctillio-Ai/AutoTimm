---
description: Resolve AutoTimm checkpoint loading, state_dict key mismatch, torch.compile, and pretrained timm weight download errors.
---

# Model Loading and Checkpoint Issues

Problems loading models and checkpoints.

## Checkpoint Compatibility

Compiled checkpoints (`torch.compile`) automatically strip `_orig_mod.` prefixes on save and adapt state dict keys on load, so checkpoints transfer cleanly between compiled and uncompiled models across Linux, macOS, and Windows without manual key rewriting or `compile_model=False`. Checkpoints also automatically capture and restore `class_names`, `image_size`, and `data_config` in `hparams`.

```python
from autotimm import ImageClassifier

# Standard load (works even if checkpoint was trained with compile_model=True)
model = ImageClassifier.load_from_checkpoint("path/to/checkpoint.ckpt")

# Load with strict=False only if you intentionally changed layers/heads
model = ImageClassifier.load_from_checkpoint(
    "path/to/checkpoint.ckpt",
    strict=False,
)

# Note: certain non-serializable params are NOT saved in checkpoints
# (save_hyperparameters ignores them). Re-supply if needed for training/eval:
#   ImageClassifier:   metrics, logging_config, transform_config, loss_fn
#   ObjectDetector:    metrics, logging_config, transform_config, cls_loss_fn, reg_loss_fn
#   SemanticSegmentor: metrics, logging_config, transform_config, class_weights, loss_fn
#   InstanceSegmentor: metrics, logging_config, transform_config, cls_loss_fn, reg_loss_fn, mask_loss_fn
#   YOLOXDetector:     metrics, logging_config, transform_config
#
# Tip: pass compile_model="auto" (or False) if you want to skip compilation on unsupported
# platforms or quick inference scripts without warnings:
model = ImageClassifier.load_from_checkpoint(
    "path/to/checkpoint.ckpt",
    compile_model="auto",
    metrics="default",
)
```

## 4-Stage Backbones in Detection & Instance Segmentation

4-stage backbones such as `convnext_*` and `swin_*` work out of the box in `ObjectDetector` and `InstanceSegmentor` — AutoTimm automatically adapts `out_indices` from `(2, 3, 4)` to `(1, 2, 3)` when a backbone has only 4 feature stages. If you pass a `FeatureBackboneConfig` with custom `out_indices`, ensure all indices are within `[0, num_stages - 1]`.

## Pretrained Model Download Failures

```python
# If download fails, manually specify cache directory
import os
os.environ["TORCH_HOME"] = "/path/to/cache"

# Or disable pretrained weights via BackboneConfig
from autotimm import BackboneConfig, ImageClassifier

model = ImageClassifier(
    backbone=BackboneConfig(model_name="resnet50", pretrained=False),
    num_classes=10,
)
```

## Version Mismatch Errors

```bash
# Check installed versions
pip list | grep torch
pip list | grep timm
pip list | grep autotimm

# Upgrade to compatible versions
pip install --upgrade torch torchvision timm
```

## Related Issues

- [Installation](../environment/installation.md) - Dependencies and versions
- [HuggingFace](../integration/huggingface.md) - HF Hub model loading
