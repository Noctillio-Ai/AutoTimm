---
description: 'API reference for AutoTimm utility functions: model discovery, architecture inspection, deterministic seeding, and library logging.'
---

# Utilities & Logging

Utility functions for model inspection, discovery, reproducibility, and library-wide logging.

## logger

Shared [loguru](https://github.com/Delgan/loguru) logger instance used throughout AutoTimm. All internal logging (trainer messages, export progress, interpretation output) goes through this logger.

### Usage Examples

#### Basic Usage

```python
from autotimm import logger

logger.info("Training started")
logger.warning("Low GPU memory")
logger.success("Model exported successfully")
logger.error("Checkpoint not found")
```

#### Adjusting Log Level

```python
from autotimm.core.logging import logger

# Suppress info messages (show only warnings and above)
logger.remove()
import sys
logger.add(sys.stderr, level="WARNING")

# Enable debug messages
logger.remove()
logger.add(sys.stderr, level="DEBUG")
```

### Default Format

```
HH:mm:ss | LEVEL    | module:function - message
```

---

## log_table

Log a formatted ASCII table using loguru.

### Usage Examples

```python
from autotimm.core.logging import log_table

log_table(
    title="Model Comparison",
    headers=["Model", "Params", "Accuracy"],
    rows=[
        ["ResNet-18", "11.7M", "94.2%"],
        ["ResNet-50", "25.6M", "96.1%"],
        ["EfficientNet-B0", "5.3M", "95.8%"],
    ],
)
```

### Parameters

| Parameter | Type | Description |
|-----------|------|-------------|
| `title` | `str` | Table title displayed above the table |
| `headers` | `list[str]` | Column header names |
| `rows` | `list[list[str]]` | List of rows, each row is a list of string values |

---

## seed_everything

Set random seeds for reproducibility across all libraries.

### API Reference

::: autotimm.seed_everything
    options:
      show_source: true

### Usage Examples

#### Default Seed

```python
from autotimm import seed_everything

# Seed all RNGs with default value (42)
seed_everything()
```

#### Deterministic Mode

```python
# Full deterministic training (slower but reproducible)
seed_everything(42, deterministic=True)
```

#### Custom Seed

```python
seed_everything(123)
```

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `seed` | `int` | `42` | Random seed value |
| `deterministic` | `bool` | `False` | Enable deterministic algorithms (may reduce performance) |

### Returns

| Type | Description |
|------|-------------|
| `int` | The seed value that was set |

### What Gets Seeded

- Python's `random` module
- NumPy's random number generator
- PyTorch (CPU & all CUDA devices)
- `PYTHONHASHSEED` environment variable
- cuDNN backend settings (when `deterministic=True`)
- `torch.use_deterministic_algorithms()` (when `deterministic=True`)

### Notes

- Setting `deterministic=True` may reduce performance due to slower deterministic algorithm implementations.
- When `deterministic=False` (default), cuDNN benchmark mode is enabled for faster training.
- All task classes support `seed` and `deterministic` parameters. By default `seed=None` (no seeding). Set `seed=42` explicitly for reproducibility.
- If `seed=None` is passed to a task class, `seed_everything()` is not called and a warning is emitted if `deterministic=True`.

---

## count_parameters

Count the number of parameters in a model.

### API Reference

::: autotimm.count_parameters
    options:
      show_source: true

### Usage Examples

#### Trainable Parameters

```python
import autotimm as at  # recommended alias

model = at.ImageClassifier(
    backbone="resnet50",
    num_classes=10,
    metrics=metrics,
)

trainable = at.count_parameters(model)
print(f"Trainable parameters: {trainable:,}")
```

#### All Parameters

```python
total = at.count_parameters(model, trainable_only=False)
print(f"Total parameters: {total:,}")
```

#### Backbone Only

```python
backbone = at.create_backbone("resnet50")
print(f"Backbone parameters: {at.count_parameters(backbone):,}")
```

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `model` | `nn.Module` | Required | PyTorch model |
| `trainable_only` | `bool` | `True` | Count only trainable params |

### Returns

| Type | Description |
|------|-------------|
| `int` | Number of parameters |

---

## list_optimizers

List available optimizers from torch and timm.

### API Reference

::: autotimm.list_optimizers
    options:
      show_source: true

### Usage Examples

#### All Optimizers

```python
import autotimm as at  # recommended alias

optimizers = at.list_optimizers()
print("Torch optimizers:", optimizers["torch"])
print("Timm optimizers:", optimizers.get("timm", []))
```

#### Torch Only

```python
optimizers = at.list_optimizers(include_timm=False)
print(optimizers["torch"])
```

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `include_timm` | `bool` | `True` | Include timm optimizers |

### Returns

| Type | Description |
|------|-------------|
| `dict[str, list[str]]` | Dict with "torch" and "timm" keys |

### Available Optimizers

Optimizers are dynamically discovered from PyTorch and timm. For full details, usage with `backbone_lr_mult` / `layer_decay`, and custom optimizers (dotted dict, Python class, or factory callable), see [Metrics, Optimizers & LR Schedulers](../user-guide/training/optimizers-schedulers-metrics.md).

**PyTorch (`torch.optim`, 15 total):**

`adadelta`, `adafactor`, `adagrad`, `adam`, `adamax`, `adamw`, `asgd`, `lbfgs`, `muon`, `nadam`, `radam`, `rmsprop`, `rprop`, `sgd`, `sparseadam`

**Timm (`timm.optim`, 23 total):**

`adabelief`, `adafactor`, `adafactorbigvision`, `adahessian`, `adamp`, `adamwlegacy`, `adan`, `adopt`, `lamb`, `laprop`, `lars`, `lion`, `lookahead`, `madgrad`, `mars`, `muon`, `nadamlegacy`, `nadamw`, `nvnovograd`, `radamlegacy`, `rmsproptf`, `sgdp`, `sgdw`

---

## list_schedulers

List available learning rate schedulers from torch and timm.

### API Reference

::: autotimm.list_schedulers
    options:
      show_source: true

### Usage Examples

#### All Schedulers

```python
import autotimm as at  # recommended alias

schedulers = at.list_schedulers()
print("Torch schedulers:", schedulers["torch"])
print("Timm schedulers:", schedulers.get("timm", []))
```

#### Torch Only

```python
schedulers = at.list_schedulers(include_timm=False)
print(schedulers["torch"])
```

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `include_timm` | `bool` | `True` | Include timm schedulers |

### Returns

| Type | Description |
|------|-------------|
| `dict[str, list[str]]` | Dict with "torch" and "timm" keys |

### Available Schedulers

Schedulers are dynamically discovered from PyTorch and timm, in addition to built-in shortcuts (`cosine`, `step`, `multistep`, `exponential`, `linear`, `polynomial`, `onecycle`, `plateau`, `cosine_with_restarts`, `yolox`), built-in linear warmup (`warmup_epochs`, `warmup_start_factor`), and custom schedulers (dotted dict, Python class, or factory callable). See [Metrics, Optimizers & LR Schedulers](../user-guide/training/optimizers-schedulers-metrics.md). Common schedulers include:

**PyTorch (15 total):**

- `chainedscheduler` - ChainedScheduler
- `constantlr` - ConstantLR
- `cosineannealinglr` - CosineAnnealingLR
- `cosineannealingwarmrestarts` - CosineAnnealingWarmRestarts
- `cycliclr` - CyclicLR
- `exponentiallr` - ExponentialLR
- `lambdalr` - LambdaLR
- `linearlr` - LinearLR
- `multiplicativelr` - MultiplicativeLR
- `multisteplr` - MultiStepLR
- `onecyclelr` - OneCycleLR
- `polynomiallr` - PolynomialLR
- `reducelronplateau` - ReduceLROnPlateau
- `sequentiallr` - SequentialLR
- `steplr` - StepLR

**Timm (6 total):**

- `cosinelrscheduler` - CosineLRScheduler
- `multisteplrscheduler` - MultiStepLRScheduler
- `plateaulrscheduler` - PlateauLRScheduler
- `polylrscheduler` - PolyLRScheduler
- `steplrscheduler` - StepLRScheduler
- `tanhlrscheduler` - TanhLRScheduler

---

## Typing & Package Metadata

AutoTimm ships with a PEP 561 `py.typed` marker (`src/autotimm/py.typed`), enabling static type checkers (such as `mypy` and `pyright`) and IDE autocomplete to use AutoTimm's inline type annotations directly.

## Interpreter Context Managers

All interpretation classes inheriting from `BaseInterpreter` (`GradCAM`, `GradCAMPlusPlus`, `IntegratedGradients`, `SmoothGrad`, `AttentionRollout`, `AttentionFlow`) implement the Python context manager protocol (`__enter__` / `__exit__`), ensuring forward/backward hooks are deterministically removed on exit:

```python
from autotimm.interpretation import GradCAM

with GradCAM(model) as cam:
    heatmap = cam.explain(image)
```

## Full Example

```python
import autotimm as at  # recommended alias

# List available options
print("=== Available Optimizers ===")
optimizers = at.list_optimizers()
for source, names in optimizers.items():
    print(f"{source}: {', '.join(names)}")

print("\n=== Available Schedulers ===")
schedulers = at.list_schedulers()
for source, names in schedulers.items():
    print(f"{source}: {', '.join(names)}")

print("\n=== Available Backbones ===")
# Search patterns
patterns = ["*resnet*", "*efficientnet*", "*vit*", "*convnext*"]
for pattern in patterns:
    models = at.list_backbones(pattern, pretrained_only=True)
    print(f"{pattern}: {len(models)} models")

print("\n=== Model Parameters ===")
for backbone_name in ["resnet18", "resnet50", "efficientnet_b0", "vit_base_patch16_224"]:
    backbone = at.create_backbone(backbone_name)
    params = at.count_parameters(backbone, trainable_only=False)
    features = backbone.num_features
    print(f"{backbone_name}: {params:,} params, {features} features")
```

Output:
```
=== Available Optimizers ===
torch: adamw, adam, sgd, rmsprop, adagrad
timm: adamp, sgdp, adabelief, radam, adahessian, lamb, lars, madgrad, novograd

=== Available Schedulers ===
torch: cosine, step, multistep, exponential, onecycle, plateau
timm: cosine_with_restarts

=== Available Backbones ===
*resnet*: 48 models
*efficientnet*: 64 models
*vit*: 98 models
*convnext*: 36 models

=== Model Parameters ===
resnet18: 11,689,512 params, 512 features
resnet50: 23,508,032 params, 2048 features
efficientnet_b0: 4,007,548 params, 1280 features
vit_base_patch16_224: 85,798,656 params, 768 features
```
