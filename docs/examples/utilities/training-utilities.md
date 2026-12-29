---
description: Runnable AutoTimm examples for automatic LR finding, batch size tuning, multi-GPU distributed training, transform backend presets, and model/data validation.
---

# Training Utilities Examples

Runnable examples for automatic hyperparameter tuning, multi-GPU training, transform backend recommendations, portable compilation, and pre-flight model/datamodule validation.

## Training Optimization Strategies

```mermaid
graph TD
    A[Training Config] --> B{Optimizations}
    B --> C1[TunerConfig: Auto LR & Batch Size]
    B --> C2["Multi-GPU DDP (devices=[0, 1])"]
    B --> C3["Mixed Precision (bf16-mixed / 16-mixed)"]
    B --> C4["compile_model='auto'"]
    B --> C5["recommend_backend() & image_backend"]
    C1 --> K[AutoTrainer.fit]
    C2 --> K
    C3 --> K
    C4 --> K
    C5 --> K

    style A fill:#2196F3,stroke:#1976D2
    style B fill:#1976D2,stroke:#1565C0
    style K fill:#2196F3,stroke:#1976D2
```

## Auto-Tuning

**Script:** [`examples/data_training/auto_tuning.py`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/data_training/auto_tuning.py)

Automatically find the optimal batch size and learning rate before training with `TunerConfig`, `metrics="default"`, and `compile_model="auto"`:

```python
from autotimm import (
    AutoTrainer,
    ImageClassifier,
    ImageDataModule,
    LoggerConfig,
    TunerConfig,
)

data = ImageDataModule(
    data_dir="./data",
    dataset_name="CIFAR10",
    image_size=224,
    batch_size=32,  # Starting batch size for tuner
    num_workers=4,
)

model = ImageClassifier(
    backbone="resnet18",
    num_classes=10,
    metrics="default",  # Accuracy + macro F1
    lr=1e-3,  # Updated automatically by LR finder
    scheduler="cosine",
    compile_model="auto",
)

trainer = AutoTrainer(
    max_epochs=10,
    accelerator="auto",
    logger=[LoggerConfig(backend="tensorboard", params={"save_dir": "logs/full_tuning"})],
    tuner_config=TunerConfig(
        auto_lr=True,
        auto_batch_size=True,
        lr_find_kwargs={"min_lr": 1e-6, "max_lr": 1.0, "num_training": 100},
        batch_size_kwargs={"mode": "power", "init_val": 16},
    ),
    checkpoint_monitor="val/accuracy",
    checkpoint_mode="max",
)

trainer.fit(model, datamodule=data)
trainer.test(model, datamodule=data)
```

| `TunerConfig` Parameter | Description | Default |
|-------------------------|-------------|---------|
| `auto_lr` | Enable automatic learning rate finding | `False` |
| `auto_batch_size` | Enable automatic batch size finding | `False` |
| `lr_find_kwargs` | Arguments forwarded to LR finder | `{"min_lr": 1e-6, "max_lr": 1.0}` |
| `batch_size_kwargs` | Arguments forwarded to batch size finder | `{"mode": "power"}` |

---

## Multi-GPU Training

**Script:** [`examples/data_training/multi_gpu_training.py`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/data_training/multi_gpu_training.py)

Train across specific GPU indices (`devices=[0, 1]`) or all available GPUs (`devices="auto"`) with DDP, mixed precision, gradient accumulation, and `compile_model="auto"`:

```python
from autotimm import AutoTrainer, ImageClassifier, ImageDataModule, LoggerConfig

data = ImageDataModule(
    data_dir="./data",
    dataset_name="CIFAR10",
    image_size=224,
    batch_size=64,  # Per-GPU batch size
    num_workers=4,
)

model = ImageClassifier(
    backbone="resnet50",
    num_classes=10,
    metrics="default",
    lr=1e-3,
    scheduler="cosine",
    label_smoothing=0.1,
    compile_model="auto",  # Compiles where supported; skips safely on MPS/Windows
)

# Effective batch size = 64 * 2 GPUs * 4 grad_accum = 512
trainer = AutoTrainer(
    max_epochs=10,
    accelerator="gpu",
    devices=[0, 1],  # Explicit GPU indices, integer count (2), or "auto"
    strategy="ddp",  # Also: "fsdp", "deepspeed_stage_2"
    precision="bf16-mixed",  # Use "16-mixed" on pre-Ampere GPUs
    accumulate_grad_batches=4,
    gradient_clip_val=1.0,
    logger=[LoggerConfig(backend="tensorboard", params={"save_dir": "logs/2gpu"})],
    checkpoint_monitor="val/accuracy",
    checkpoint_mode="max",
)

trainer.fit(model, datamodule=data)
```

---

## Transform Backend Recommendation

**Script:** [`examples/data_training/preset_manager.py`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/data_training/preset_manager.py)

Choose task-appropriate transform backends, presets, rectangular `image_size`, and `image_backend` (`"auto" | "pil" | "opencv"`):

```python
from autotimm import (
    ImageDataModule,
    TransformConfig,
    compare_backends,
    list_transform_presets,
    recommend_backend,
)

# Classification recommendation -> TransformConfig with image_backend
rec = recommend_backend(task="classification", needs_advanced_augmentation=True)
config = rec.to_config(image_size=224, image_backend="opencv")

data = ImageDataModule(
    data_dir="./data",
    transform_config=config,
    backbone="resnet50",
)

# Detection recommendation with rectangular image_size=(height, width)
det_rec = recommend_backend(task="detection")
det_config = det_rec.to_config(
    image_size=(384, 512),
    image_backend="opencv",
    min_bbox_area=10,
)

# Inspect all presets & compare backends programmatically
print(list_transform_presets(backend="albumentations"))
compare_backends(verbose=True)
```

---

## Pre-Flight Model & Data Validation (`validate_compatibility`)

Catch mismatched `num_classes` (or `num_labels`) and `ignore_index` settings between your model and datamodule before training starts — `AutoTrainer.fit()` runs this check automatically, and you can also call `validate_compatibility()` directly:

```python
from autotimm import ImageClassifier, ImageDataModule
from autotimm.training.trainer import validate_compatibility

data = ImageDataModule(data_dir="./data", dataset_name="CIFAR10", image_size=224)
data.setup("fit")

model = ImageClassifier(backbone="resnet18", num_classes=data.num_classes, metrics="default")

# Raises ValueError immediately if model.num_classes != data.num_classes
# or model.ignore_index != data.ignore_index
validate_compatibility(model, data)
```

---

> [!NOTE]
> **Deprecated script:** `performance_optimization_demo.py` has been moved to [`examples/deprecated/`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/deprecated/README.md). For interpretation caching and batching, see [`interpretation/interactive_visualization_demo.py`](interpretation.md#interactive-visualization); for training optimizations (`compile_model="auto"`, mixed precision, multi-GPU, auto-tuning), see `auto_tuning.py` and `multi_gpu_training.py` above.

## Running Examples

```bash
python examples/data_training/auto_tuning.py
python examples/data_training/multi_gpu_training.py
python examples/data_training/preset_manager.py
```

**See Also:**

- [Training User Guide](../../user-guide/training/training.md) - Full training documentation
- [Reproducibility Example](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/utilities/reproducibility.py) - Deterministic seeding with `seed_everything()`
- [Custom Loss Functions](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/utilities/custom_loss_functions.py) - `LossRegistry` and custom losses
