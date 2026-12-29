---
description: Runnable AutoTimm examples for configuring torchmetrics and experiment logging with TensorBoard, MLflow, Weights & Biases, and CSV.
---

# Logging and Metrics Examples

Runnable examples for multi-backend experiment tracking (TensorBoard, CSV, MLflow, Weights & Biases) and detailed per-class evaluation. For comprehensive reference documentation, see the [Logging Guide](../../user-guide/guides/logging.md) and [Metrics Guide](../../user-guide/evaluation/metrics.md).

## Multiple Loggers

**Script:** [`examples/logging_inference/multiple_loggers.py`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/logging_inference/multiple_loggers.py)

Combine TensorBoard, CSV, MLflow, and Weights & Biases simultaneously using `LoggerManager` and `LoggerConfig`:

```python
from autotimm import (
    AutoTrainer,
    ImageClassifier,
    ImageDataModule,
    LoggerConfig,
    LoggerManager,
    LoggingConfig,
)

data = ImageDataModule(
    data_dir="./data",
    dataset_name="CIFAR10",
    image_size=224,
    batch_size=64,
    num_workers=4,
)

# Use metrics="default" for Accuracy + macro F1, or pass custom MetricConfig entries
model = ImageClassifier(
    backbone="resnet18",
    num_classes=10,
    metrics="default",
    logging_config=LoggingConfig(
        log_learning_rate=True,
        log_gradient_norm=True,
    ),
    lr=1e-3,
    scheduler="cosine",
    compile_model="auto",
)

logger_manager = LoggerManager(
    configs=[
        LoggerConfig(backend="tensorboard", params={"save_dir": "logs/tensorboard", "name": "cifar10_run"}),
        LoggerConfig(backend="csv", params={"save_dir": "logs/csv", "name": "cifar10_run"}),
        # Optional: uncomment when mlflow / wandb are installed
        # LoggerConfig(
        #     backend="mlflow",
        #     params={"experiment_name": "cifar10-resnet18", "tracking_uri": "file:./mlruns"},
        # ),
        # LoggerConfig(
        #     backend="wandb",
        #     params={"project": "autotimm-cifar10", "name": "resnet18-run"},
        # ),
    ]
)

trainer = AutoTrainer(
    max_epochs=10,
    accelerator="auto",
    logger=logger_manager,
    checkpoint_monitor="val/accuracy",
    checkpoint_mode="max",
    tuner_config=False,
)

trainer.fit(model, datamodule=data)
trainer.test(model, datamodule=data)
```

> [!NOTE]
> **Deprecated script:** The standalone `mlflow_tracking.py` script has been moved to [`examples/deprecated/`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/deprecated/README.md) and consolidated into `multiple_loggers.py`, which covers TensorBoard, CSV, MLflow, and Weights & Biases in one place.

---

## Detailed Evaluation

**Script:** [`examples/logging_inference/detailed_evaluation.py`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/logging_inference/detailed_evaluation.py)

Enable automatic confusion-matrix logging via `LoggingConfig(log_learning_rate=True, log_gradient_norm=False, log_confusion_matrix=True)` alongside custom per-class metrics (`MetricConfig`), and compute a full classification report and confusion matrix on the test set:

```python
import torch
from torchmetrics import ConfusionMatrix

from autotimm import (
    AutoTrainer,
    ImageClassifier,
    ImageDataModule,
    LoggerConfig,
    LoggingConfig,
    MetricConfig,
)

metrics = [
    MetricConfig(
        name="accuracy",
        backend="torchmetrics",
        metric_class="Accuracy",
        params={"task": "multiclass"},
        stages=["train", "val", "test"],
        prog_bar=True,
    ),
    MetricConfig(
        name="f1_macro",
        backend="torchmetrics",
        metric_class="F1Score",
        params={"task": "multiclass", "average": "macro"},
        stages=["val", "test"],
    ),
    MetricConfig(
        name="precision",
        backend="torchmetrics",
        metric_class="Precision",
        params={"task": "multiclass", "average": "macro"},
        stages=["val", "test"],
    ),
    MetricConfig(
        name="recall",
        backend="torchmetrics",
        metric_class="Recall",
        params={"task": "multiclass", "average": "macro"},
        stages=["val", "test"],
    ),
]

model = ImageClassifier(
    backbone="resnet18",
    num_classes=10,
    metrics=metrics,
    logging_config=LoggingConfig(
        log_learning_rate=True,
        log_gradient_norm=False,
        log_confusion_matrix=True,
    ),
    compile_model="auto",
)

trainer = AutoTrainer(
    max_epochs=5,
    logger=[LoggerConfig(backend="tensorboard", params={"save_dir": "logs/evaluation"})],
    checkpoint_monitor="val/accuracy",
    checkpoint_mode="max",
)
trainer.fit(model, datamodule=data)
trainer.test(model, datamodule=data)

# Collect test predictions via model.predict() and build a confusion matrix
data.setup("test")
preds, targets = [], []
for x, y in data.test_dataloader():
    preds.append(model.predict(x).argmax(dim=-1).cpu())
    targets.append(y)

cm = ConfusionMatrix(task="multiclass", num_classes=10)(torch.cat(preds), torch.cat(targets))
print(cm)
```

---

## Running Examples

```bash
python examples/logging_inference/multiple_loggers.py
python examples/logging_inference/detailed_evaluation.py
```

**See Also:**

- [Logging User Guide](../../user-guide/guides/logging.md) - Full logging documentation
- [Metrics User Guide](../../user-guide/evaluation/metrics.md) - Detailed metrics configuration
