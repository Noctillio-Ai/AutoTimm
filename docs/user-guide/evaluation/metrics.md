---
description: Configure explicit torchmetrics evaluation in AutoTimm with MetricConfig and MetricManager across train, validation, and test.
---

# Metrics

AutoTimm supports both a one-line **`metrics="default"`** preset for every task and full explicit metric configuration through `MetricConfig` and `MetricManager`. For the full inventory of all `torchmetrics` classes alongside optimizers and LR schedulers, see [Metrics, Optimizers & LR Schedulers](../training/optimizers-schedulers-metrics.md).

## Quick Start: `metrics="default"`

Pass `metrics="default"` to any AutoTimm task model to get sensible per-task defaults automatically:

```python
from autotimm import (
    ImageClassifier,
    ObjectDetector,
    YOLOXDetector,
    SemanticSegmentor,
    InstanceSegmentor,
)

# Classification: Accuracy + macro F1 (multi-class or multi-label) on train/val/test
clf = ImageClassifier(backbone="resnet50", num_classes=10, metrics="default")

# Semantic Segmentation: multiclass JaccardIndex (mIoU, respects ignore_index) on val/test
seg = SemanticSegmentor(backbone="resnet50", num_classes=19, ignore_index=255, metrics="default")

# Object Detection / YOLOX: COCO bbox MeanAveragePrecision on val/test
det = ObjectDetector(backbone="resnet50", num_classes=80, metrics="default")
yolox = YOLOXDetector(model_name="yolox-s", num_classes=80, metrics="default")

# Instance Segmentation: COCO mask MeanAveragePrecision on val/test
inst = InstanceSegmentor(backbone="resnet50", num_classes=80, metrics="default")
```

For full control over metric names, parameters, stages, and custom classes, configure `MetricConfig` objects directly as shown below.

## Metric Lifecycle

### Configure & Attach

```mermaid
graph LR
    A[MetricConfig] --> B[MetricManager]
    B --> C[Attach to Model]
    C --> D{Training Loop}

    style A fill:#1565C0,stroke:#0D47A1
    style B fill:#1976D2,stroke:#1565C0
    style C fill:#1976D2,stroke:#1565C0
    style D fill:#FF9800,stroke:#F57C00
```

### Compute & Log

```mermaid
graph TD
    A{Training Loop} -->|Each Step| B[Update Metric State]
    A -->|Epoch End| C[Aggregate & Reset]
    B --> D[Log Step Metrics]
    C --> E[Log Epoch Metrics]
    D --> F{Logger Backend}
    E --> F
    F --> G1[TensorBoard]
    F --> G2[Weights & Biases]
    F --> G3[MLflow]
    C --> H[Progress Bar]

    style A fill:#FF9800,stroke:#F57C00
    style B fill:#1976D2,stroke:#1565C0
    style C fill:#1976D2,stroke:#1565C0
    style D fill:#1976D2,stroke:#1565C0
    style E fill:#1976D2,stroke:#1565C0
    style F fill:#FF9800,stroke:#F57C00
    style G1 fill:#4CAF50,stroke:#388E3C
    style G2 fill:#4CAF50,stroke:#388E3C
    style G3 fill:#4CAF50,stroke:#388E3C
    style H fill:#4CAF50,stroke:#388E3C
```

## MetricConfig

### Basic Configuration

```python
import autotimm as at  # recommended alias
from autotimm import MetricConfig

accuracy = MetricConfig(
    name="accuracy",                    # Unique identifier
    backend="torchmetrics",             # "torchmetrics" or "custom"
    metric_class="Accuracy",            # Class name in torchmetrics
    params={"task": "multiclass"},      # Constructor parameters
    stages=["train", "val", "test"],    # Where to compute
    prog_bar=True,                      # Show in progress bar
)
```

### MetricConfig Parameters

| Parameter | Required | Description |
|-----------|----------|-------------|
| `name` | Yes | Unique identifier for logging |
| `backend` | Yes | `"torchmetrics"` or `"custom"` |
| `metric_class` | Yes | Class name, dotted path, Python class, factory callable, or `nn.Module` instance (for `backend="custom"`) |
| `params` | Yes | Constructor parameters |
| `stages` | Yes | List: `"train"`, `"val"`, `"test"` |
| `log_on_step` | No | Log each step (default: `False`) |
| `log_on_epoch` | No | Log each epoch (default: `True`) |
| `prog_bar` | No | Show in progress bar (default: `False`) |

## Torchmetrics Backend

### Common Metrics

```python
from autotimm import MetricConfig

metrics = [
    # Accuracy
    MetricConfig(
        name="accuracy",
        backend="torchmetrics",
        metric_class="Accuracy",
        params={"task": "multiclass"},
        stages=["train", "val", "test"],
        prog_bar=True,
    ),
    # F1 Score
    MetricConfig(
        name="f1",
        backend="torchmetrics",
        metric_class="F1Score",
        params={"task": "multiclass", "average": "macro"},
        stages=["val", "test"],
    ),
    # Precision
    MetricConfig(
        name="precision",
        backend="torchmetrics",
        metric_class="Precision",
        params={"task": "multiclass", "average": "macro"},
        stages=["val", "test"],
    ),
    # Recall
    MetricConfig(
        name="recall",
        backend="torchmetrics",
        metric_class="Recall",
        params={"task": "multiclass", "average": "macro"},
        stages=["val", "test"],
    ),
]
```

### Top-K Accuracy

```python
MetricConfig(
    name="top5_accuracy",
    backend="torchmetrics",
    metric_class="Accuracy",
    params={"task": "multiclass", "top_k": 5},
    stages=["val", "test"],
)
```

### Per-Class Metrics

```python
MetricConfig(
    name="f1_per_class",
    backend="torchmetrics",
    metric_class="F1Score",
    params={"task": "multiclass", "average": "none"},
    stages=["test"],
)
```

### Concrete `Multiclass*` and `Multilabel*` Classes

In addition to generic wrappers (`Accuracy`, `F1Score`, etc. with `params={"task": ...}`), you can reference concrete classes from `torchmetrics.classification` directly (e.g., `MulticlassAccuracy`, `MulticlassF1Score`, `MultilabelAccuracy`, `MultilabelAUROC`). `MetricManager` inspects each metric's constructor signature and only passes `num_classes` or `num_labels` when accepted:

```python
metrics = [
    MetricConfig(
        name="mc_acc",
        backend="torchmetrics",
        metric_class="MulticlassAccuracy",
        params={"average": "macro"},  # num_classes auto-injected
        stages=["val", "test"],
    ),
]
```

### Probability & Ranking Metrics (`AUROC`, `AveragePrecision`)

In `ImageClassifier`, probability- and ranking-based metrics — including `AUROC`, `BinaryAUROC`, `MulticlassAUROC`, `MultilabelAUROC`, `AveragePrecision`, `BinaryAveragePrecision`, `MulticlassAveragePrecision`, `MultilabelAveragePrecision`, and `MultilabelRankingAveragePrecision` — automatically receive class probabilities (softmax for multi-class, sigmoid for multi-label) rather than thresholded predictions:

```python
metrics = [
    MetricConfig(
        name="auroc",
        backend="torchmetrics",
        metric_class="AUROC",
        params={"task": "multiclass"},
        stages=["val", "test"],
    ),
    MetricConfig(
        name="ap",
        backend="torchmetrics",
        metric_class="AveragePrecision",
        params={"task": "multiclass"},
        stages=["val", "test"],
    ),
]
```

### Segmentation Metrics (`torchmetrics.segmentation`)

`MetricManager` also resolves classes from `torchmetrics.segmentation`, such as `MeanIoU` and `DiceScore`, in addition to `JaccardIndex`:

```python
seg_metrics = [
    MetricConfig(
        name="mean_iou",
        backend="torchmetrics",
        metric_class="MeanIoU",
        params={"num_classes": 19},
        stages=["val", "test"],
        prog_bar=True,
    ),
    MetricConfig(
        name="dice",
        backend="torchmetrics",
        metric_class="DiceScore",
        params={"num_classes": 19},
        stages=["val", "test"],
    ),
]
```

### Binary Classification

```python
metrics = [
    MetricConfig(
        name="accuracy",
        backend="torchmetrics",
        metric_class="Accuracy",
        params={"task": "binary"},
        stages=["train", "val", "test"],
    ),
    MetricConfig(
        name="auroc",
        backend="torchmetrics",
        metric_class="AUROC",
        params={"task": "binary"},
        stages=["val", "test"],
    ),
]
```

## Custom Metrics

Create custom metrics by subclassing `torchmetrics.Metric`:

```python
# mypackage/metrics.py
import torch
import torchmetrics

class CustomAccuracy(torchmetrics.Metric):
    def __init__(self, threshold=0.5):
        super().__init__()
        self.threshold = threshold
        self.add_state("correct", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, preds, target):
        self.correct += (preds == target).sum()
        self.total += target.numel()

    def compute(self):
        return self.correct.float() / self.total
```

Use in AutoTimm (supported across classification, segmentation, object detection, YOLOX, and instance segmentation tasks) via any of 4 forms—a dotted import path (YAML/CLI-friendly), a direct Python class, a factory callable, or a pre-instantiated `nn.Module`/`torchmetrics.Metric` (deep-copied per stage for isolated state):

```python
# 1. Dotted import path (best for YAML / CLI)
MetricConfig(
    name="custom_accuracy",
    backend="custom",
    metric_class="mypackage.metrics.CustomAccuracy",
    params={"threshold": 0.5},
    stages=["val"],
)

# 2. Direct Python class
MetricConfig(
    name="custom_accuracy_cls",
    backend="custom",
    metric_class=CustomAccuracy,
    params={"threshold": 0.5},
    stages=["val"],
)

# 3. Factory callable
MetricConfig(
    name="custom_accuracy_fn",
    backend="custom",
    metric_class=lambda: CustomAccuracy(threshold=0.5),
    stages=["val"],
)

# 4. Pre-instantiated Module / Metric (deep-copied per stage)
MetricConfig(
    name="custom_accuracy_inst",
    backend="custom",
    metric_class=CustomAccuracy(threshold=0.5),
    stages=["train", "val", "test"],
)
```

For detection (`ObjectDetector`, `YOLOXDetector`) and instance segmentation (`InstanceSegmentor`), custom metrics receive `(preds, targets)` in the same `list[dict]` format used by `MeanAveragePrecision`, and scalar or dict results are logged automatically.

## MetricManager

`MetricManager` provides programmatic access to metrics across training stages.

### Direct Usage

```python
from autotimm import MetricConfig, MetricManager


def main():
    metric_configs = [
        MetricConfig(
            name="accuracy",
            backend="torchmetrics",
            metric_class="Accuracy",
            params={"task": "multiclass"},
            stages=["train", "val", "test"],
        ),
        MetricConfig(
            name="f1",
            backend="torchmetrics",
            metric_class="F1Score",
            params={"task": "multiclass", "average": "macro"},
            stages=["val"],
        ),
    ]

    manager = MetricManager(configs=metric_configs, num_classes=10)

    # Access metrics by stage
    train_metrics = manager.get_train_metrics()  # ModuleDict
    val_metrics = manager.get_val_metrics()
    test_metrics = manager.get_test_metrics()

    # Access metrics by name
    accuracy = manager.get_metric_by_name("accuracy")
    accuracy_val = manager.get_metric_by_name("accuracy", stage="val")

    # Access config by name
    config = manager.get_config_by_name("accuracy")
    print(config.stages)  # ["train", "val", "test"]

    # Iterate over configs
    for config in manager:
        print(f"{config.name}: {config.stages}")

    # Access by index
    first_config = manager[0]
    print(f"Number of metrics: {len(manager)}")


if __name__ == "__main__":
    main()
```

### In ImageClassifier

Pass either a list of configs or a MetricManager:

```python
from autotimm import ImageClassifier, MetricConfig, MetricManager


def main():
    metric_configs = [
        MetricConfig(
            name="accuracy",
            backend="torchmetrics",
            metric_class="Accuracy",
            params={"task": "multiclass"},
            stages=["train", "val", "test"],
        ),
    ]

    # Option 1: List of configs (auto-creates MetricManager)
    model = ImageClassifier(
        backbone="resnet50",
        num_classes=10,
        metrics=metric_configs,
    )

    # Option 2: Pre-built MetricManager (recommended)
    manager = MetricManager(configs=metric_configs, num_classes=10)
    model = ImageClassifier(
        backbone="resnet50",
        num_classes=10,
        metrics=manager,
    )


if __name__ == "__main__":
    main()
```

## LoggingConfig

Control enhanced logging behavior:

```python
from autotimm import LoggingConfig

logging_config = LoggingConfig(
    log_learning_rate=True,       # Log LR each step
    log_gradient_norm=True,       # Log gradient norms
    log_weight_norm=False,        # Log weight norms
    log_confusion_matrix=True,    # Log confusion matrix each epoch
    log_predictions=False,        # Log sample predictions
    predictions_per_epoch=8,      # Number of predictions to log
    verbosity=1,                  # 0=minimal, 1=normal, 2=verbose
)

model = ImageClassifier(
    backbone="resnet50",
    num_classes=10,
    metrics=metrics,
    logging_config=logging_config,
)
```

### LoggingConfig Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `log_learning_rate` | Required | Log current learning rate |
| `log_gradient_norm` | Required | Log gradient norms |
| `log_weight_norm` | `False` | Log weight norms |
| `log_confusion_matrix` | `False` | Log confusion matrix at epoch end |
| `log_predictions` | `False` | Log sample predictions |
| `predictions_per_epoch` | `8` | Number of predictions to log |
| `verbosity` | `1` | Logging verbosity (0, 1, 2) |

## Full Example

```python
from autotimm import (
    AutoTrainer,
    ImageClassifier,
    ImageDataModule,
    LoggerConfig,
    LoggingConfig,
    MetricConfig,
    MetricManager,
)


def main():
    # Comprehensive metrics
    metric_configs = [
        MetricConfig(
            name="accuracy",
            backend="torchmetrics",
            metric_class="Accuracy",
            params={"task": "multiclass"},
            stages=["train", "val", "test"],
            prog_bar=True,
        ),
        MetricConfig(
            name="top5_accuracy",
            backend="torchmetrics",
            metric_class="Accuracy",
            params={"task": "multiclass", "top_k": 5},
            stages=["val", "test"],
        ),
        MetricConfig(
            name="f1",
            backend="torchmetrics",
            metric_class="F1Score",
            params={"task": "multiclass", "average": "macro"},
            stages=["val", "test"],
            prog_bar=True,
        ),
        MetricConfig(
            name="precision",
            backend="torchmetrics",
            metric_class="Precision",
            params={"task": "multiclass", "average": "macro"},
            stages=["test"],
        ),
        MetricConfig(
            name="recall",
            backend="torchmetrics",
            metric_class="Recall",
            params={"task": "multiclass", "average": "macro"},
            stages=["test"],
        ),
    ]

    # Create MetricManager
    metric_manager = MetricManager(configs=metric_configs, num_classes=10)

    # Enhanced logging
    logging_config = LoggingConfig(
        log_learning_rate=True,
        log_gradient_norm=True,
        log_confusion_matrix=True,
    )

    # Data
    data = ImageDataModule(
        data_dir="./data",
        dataset_name="CIFAR10",
        image_size=224,
        batch_size=64,
    )

    # Model
    model = ImageClassifier(
        backbone="resnet50",
        num_classes=10,
        metrics=metric_manager,
        logging_config=logging_config,
    )

    # Trainer with TensorBoard
    trainer = AutoTrainer(
        max_epochs=10,
        logger=[LoggerConfig(backend="tensorboard", params={"save_dir": "logs"})],
    )

    trainer.fit(model, datamodule=data)
    trainer.test(model, datamodule=data)


if __name__ == "__main__":
    main()
```

The logged metrics will appear as:

- `train/accuracy`
- `train/loss`
- `val/accuracy`
- `val/f1`
- `val/loss`
- `test/accuracy`
- `test/f1`
- `test/precision`
- `test/recall`
- `train/lr` (if log_learning_rate=True)
- `train/grad_norm` (if log_gradient_norm=True)
- `val/confusion_matrix` (image, if log_confusion_matrix=True)
