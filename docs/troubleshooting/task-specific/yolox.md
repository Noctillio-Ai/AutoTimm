---
description: Fix YOLOX object detection training issues in AutoTimm including pretrained weights, mosaic augmentation, and low mAP scores.
---

# YOLOX Training Issues

Problems specific to YOLOX object detection.

## CUDA Out of Memory with YOLOX

**Solutions:**

```python
# 1. Reduce batch size
data = DetectionDataModule(batch_size=8, ...)

# 2. Use gradient accumulation for effective larger batch
trainer = AutoTrainer(accumulate_grad_batches=8, ...)

# 3. Use smaller model
model = YOLOXDetector(model_name="yolox-s", ...)  # Instead of yolox-l
```

## YOLOX Slow Training

**Solutions:**

```python
# 1. Use mixed precision
trainer = AutoTrainer(precision="16-mixed", ...)

# 2. Reduce image size
data = DetectionDataModule(image_size=416, ...)

# 3. Reduce workers if CPU-bound
data = DetectionDataModule(num_workers=2, ...)
```

## YOLOX Poor Performance

**Solution:** Use official pretrained weights (especially on small datasets) and official training settings. AutoTimm's `YOLOXPAFPN` matches official Megvii checkpoints directly for `yolox-tiny`, `yolox-s`, `yolox-m`, `yolox-l`, and `yolox-x` (not available for `yolox-nano`):

```python
model = YOLOXDetector(
    model_name="yolox-s",
    num_classes=80,
    pretrained=True,      # Load official Megvii COCO backbone & PAFPN weights
    lr=0.01,              # Official LR for batch size 64 (scale linearly for smaller batches)
    optimizer="sgd",      # Also supports "adam", "adamw", "rmsprop", or custom dict
    scheduler="yolox",    # YOLOX scheduler (keep total_epochs == trainer max_epochs)
    total_epochs=300,
)

data = DetectionDataModule(batch_size=64, ...)  # Proper batch size
```

!!! note "Multi-GPU DDP"
    `YOLOXHead` allocates per-level learnable `scales` matching `len(strides)` (3 for `YOLOXDetector`), so DDP training works without unused-parameter errors.

## Related Issues

- [OOM Errors](../performance/oom-errors.md) - Memory optimization
- [Slow Training](../performance/slow-training.md) - Performance tips
- [Convergence](../training/convergence.md) - Training issues
