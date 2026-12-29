---
description: Runnable AutoTimm examples for automated hyperparameter optimization of HuggingFace vision models using Optuna.
---

# Hyperparameter Tuning with Optuna

**Script:** [`examples/data_training/hf_hyperparameter_tuning.py`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/data_training/hf_hyperparameter_tuning.py)

Automate hyperparameter search, accuracy-vs-latency multi-objective optimization, and early trial pruning with Optuna and HuggingFace Hub vision backbones.

## Prerequisites

```bash
pip install optuna optuna-dashboard
```

## Basic Hyperparameter Search

Use `metrics="default"` (which logs `val/accuracy` and `val/f1` automatically), `compile_model="auto"`, and `logger=False` inside each Optuna trial:

```python
import optuna
import torch
from optuna.trial import Trial

from autotimm import AutoTrainer, ImageClassifier, ImageDataModule


def objective(trial: Trial) -> float:
    lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)
    batch_size = trial.suggest_categorical("batch_size", [16, 32, 64, 128])
    backbone = trial.suggest_categorical(
        "backbone",
        [
            "hf-hub:timm/resnet18.a1_in1k",
            "hf-hub:timm/resnet34.a1_in1k",
            "hf-hub:timm/mobilenetv3_small_100.lamb_in1k",
        ],
    )

    data = ImageDataModule(
        data_dir="./data",
        dataset_name="CIFAR10",
        image_size=224,
        batch_size=batch_size,
        num_workers=4,
    )

    model = ImageClassifier(
        backbone=backbone,
        num_classes=10,
        metrics="default",  # Automatically logs val/accuracy and val/f1
        lr=lr,
        weight_decay=weight_decay,
        compile_model="auto",
    )

    trainer = AutoTrainer(
        max_epochs=3,
        accelerator="auto",
        enable_checkpointing=False,
        logger=False,
        tuner_config=False,
    )
    trainer.fit(model, datamodule=data)

    acc = trainer.callback_metrics.get("val/accuracy", 0.0)
    return acc.item() if torch.is_tensor(acc) else float(acc)


study = optuna.create_study(direction="maximize", study_name="hf_model_optimization")
study.optimize(objective, n_trials=50)

print(f"Best val/accuracy: {study.best_value:.4f}")
print(f"Best params:       {study.best_params}")
```

---

## Multi-Objective Optimization (Accuracy vs. Latency)

Optimize validation accuracy and inference latency simultaneously to inspect the Pareto front:

```python
import time
import torch
import optuna
from optuna.trial import Trial
from autotimm import ImageClassifier


def multi_objective(trial: Trial) -> tuple[float, float]:
    backbone = trial.suggest_categorical(
        "backbone",
        [
            "hf-hub:timm/resnet18.a1_in1k",
            "hf-hub:timm/efficientnet_b0.ra_in1k",
            "hf-hub:timm/mobilenetv3_small_100.lamb_in1k",
        ],
    )
    lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)

    model = ImageClassifier(backbone=backbone, num_classes=10, lr=lr, compile_model="auto").eval()

    dummy = torch.randn(1, 3, 224, 224)
    with torch.inference_mode():
        for _ in range(5):
            model(dummy)
        start = time.time()
        for _ in range(25):
            model(dummy)
        latency_ms = (time.time() - start) / 25 * 1000

    # Replace with trainer.fit() + val/accuracy in production
    simulated_accuracy = 0.85
    return simulated_accuracy, -latency_ms


study = optuna.create_study(
    directions=["maximize", "maximize"],
    study_name="accuracy_speed_tradeoff",
)
study.optimize(multi_objective, n_trials=30)

for trial in study.best_trials:
    print(f"Trial {trial.number}: acc={trial.values[0]:.4f}, latency={-trial.values[1]:.2f} ms")
```

---

## Early Pruning & Visualization

Stop unpromising trials early with `MedianPruner` and inspect results with Optuna's interactive plots or live dashboard:

```python
import optuna
from optuna.visualization import (
    plot_optimization_history,
    plot_parallel_coordinate,
    plot_param_importances,
)

study = optuna.create_study(
    direction="maximize",
    pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=2),
    storage="sqlite:///optuna.db",
    study_name="autotimm_hpo",
    load_if_exists=True,
)
study.optimize(objective, n_trials=50)

plot_optimization_history(study).write_html("optimization_history.html")
plot_param_importances(study).write_html("param_importances.html")
plot_parallel_coordinate(study).write_html("parallel_coordinate.html")

# Launch live dashboard:
# optuna-dashboard sqlite:///optuna.db
```

---

## Architecture-Aware Search Spaces

| Architecture Family | Learning Rate (log) | Weight Decay | Batch Size | Tips |
|---------------------|---------------------|--------------|------------|------|
| **CNNs** (ResNet, ConvNeXt, EfficientNet) | `1e-4` – `3e-3` | `1e-4` – `1e-2` | `32`, `64`, `128` | AdamW or SGD with cosine schedule |
| **Vision Transformers** (ViT, Swin, DeiT) | `1e-5` – `5e-4` | `0.01` – `0.1` | `16`, `32` | Use AdamW, gradient clipping, and optional `freeze_backbone=True` warmup |

## Run the Example

```bash
python examples/data_training/hf_hyperparameter_tuning.py
```

## Related Examples

- [HuggingFace Hub Models](../integration/huggingface-hub.md)
- [Transfer Learning](../integration/hf_transfer_learning.md)
- [Custom Data](hf_custom_data.md)
- [Optuna Documentation](https://optuna.readthedocs.io/)
