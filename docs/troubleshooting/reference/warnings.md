---
description: Quick reference explaining common AutoTimm, PyTorch Lightning, and timm warning messages and when to address or silence them.
---

# Common Warning Messages

Quick reference for common warning messages.

| Warning | Meaning | Action |
|---------|---------|--------|
| `UserWarning: The dataloader does not have many workers` | Slow data loading | Increase `num_workers` |
| `UserWarning: Trying to infer the batch_size` | Can't determine batch size | Explicitly set in datamodule |
| `UserWarning: The number of training batches is very small` | Epoch finishes quickly | Increase dataset size or reduce batch size |
| `FutureWarning: Passing (type, 1) for ndim` | Deprecated numpy usage | Update to latest version |
| `UserWarning: Mixed precision is not supported on CPU` | Using wrong accelerator | Switch to GPU or remove precision flag |
| `UserWarning: warmup_epochs=... is ignored for ReduceLROnPlateau / OneCycleLR` | Scheduler incompatible with `SequentialLR` warmup | Pass `warmup_epochs=0` (or use `pct_start` for `OneCycleLR`) |
| `UserWarning: TunerConfig(auto_batch_size=True) is not supported with multi-device / distributed` | Lightning `BatchSizeFinder` does not support DDP | Set `auto_batch_size=False` or let `AutoTrainer` auto-disable it |
| `UserWarning: balanced_sampling=True uses a WeightedRandomSampler...` | DDP `DistributedSampler` overrides `WeightedRandomSampler` | Pass `use_distributed_sampler=False` or disable `balanced_sampling` |
| `UserWarning: ... image_size / ignore_index / min_bbox_area differs from TransformConfig` | Both DataModule and `TransformConfig` set conflicting values | Set the value on `TransformConfig` (or match both) |
| `UserWarning: GradualUnfreezeCallback ... layer_decay will not be applied` | Backbone is frozen before `configure_optimizers()` | Choose either `GradualUnfreezeCallback` or `layer_decay` |
| `UserWarning: Both loss_fn=... and loss_type=... were provided` | Legacy `loss_type` ignored when `loss_fn` is set | Remove `loss_type` and use `loss_fn` only |
| `UserWarning: centerness_loss_weight / regress_ranges has no effect when detection_arch='yolox'` | FCOS-only parameters passed to YOLOX | Remove FCOS-only parameters when `detection_arch="yolox"` |
| `UserWarning: logging_config.log_confusion_matrix=True is not supported for multi-label` | Confusion matrix is multiclass-only | Set `log_confusion_matrix=False` when `multi_label=True` |

## Understanding Warnings

### UserWarning

User warnings are informational and usually don't break training:
- **Data loader warnings**: See [Slow Training](../performance/slow-training.md)
- **Batch size warnings**: Usually safe to ignore if training works
- **Mixed precision warnings**: See [Device Errors](../environment/device-errors.md)

### FutureWarning

Future warnings indicate deprecated features:
- Update dependencies to latest versions
- Check AutoTimm documentation for new APIs

### DeprecationWarning

Deprecation warnings suggest updating code:
- Review recent changes in package documentation
- Update to new recommended patterns

## Suppressing Warnings

```python
import warnings

# Suppress specific warning
warnings.filterwarnings("ignore", message=".*dataloader.*")

# Suppress all warnings (not recommended)
warnings.filterwarnings("ignore")
```

## Related Pages

- [Error Reference](error-reference.md) - Common errors
- [Data Loading](../data/data-loading.md) - Data loader warnings
- [Device Errors](../environment/device-errors.md) - Hardware warnings
