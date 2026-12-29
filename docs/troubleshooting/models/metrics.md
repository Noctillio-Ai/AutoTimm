---
description: Troubleshoot AutoTimm metric calculation errors, num_classes mismatches, mAP evaluation issues, and stage logging problems.
---

# Metric Calculation Issues

Problems with metric configuration and values.

## Unexpected Metric Values

**Problem:** Metrics return 0, NaN, or unexpected values

**Solutions:**

```python
import autotimm as at  # recommended alias
from autotimm import ImageClassifier, MetricConfig, validate_compatibility

# 1. Start with metrics="default" for sensible per-task defaults
model = ImageClassifier(backbone="resnet50", num_classes=10, metrics="default")

# Or configure explicitly (supports generic names, Multiclass*/Multilabel* classes,
# probability metrics like AUROC/AveragePrecision, and torchmetrics.segmentation metrics)
metrics = [
    MetricConfig(
        name="accuracy",
        backend="torchmetrics",
        metric_class="Accuracy",
        params={
            "task": "multiclass",  # Must match: binary, multiclass, multilabel
        },
        stages=["train", "val"],
    ),
    MetricConfig(
        name="auroc",
        backend="torchmetrics",
        metric_class="AUROC",
        params={"task": "multiclass"},  # AutoTimm automatically passes probabilities
        stages=["val"],
    ),
]

# 2. Check model/datamodule compatibility (also runs automatically in AutoTrainer.fit())
validate_compatibility(model, datamodule)

# 3. Verify label encoding
# For classification: labels should be integers 0 to num_classes-1
# For segmentation: mask pixels in [0, num_classes-1] or equal to ignore_index
# For detection: boxes in xyxy format internally
```

## Detection mAP Issues

```python
# Common issue: bbox format mismatch
from autotimm import ObjectDetector

model = ObjectDetector(
    backbone="resnet50",
    num_classes=10,
)

# Verify annotation format:
# COCO annotation files use [x, y, width, height]; AutoTimm's datasets
# convert to [x1, y1, x2, y2] internally, which is what the model
# and torchmetrics' MeanAveragePrecision expect
```

## Related Issues

- [Data Loading](../data/data-loading.md) - Data format issues
- [Convergence](../training/convergence.md) - Training issues affecting metrics
