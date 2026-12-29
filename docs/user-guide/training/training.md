---
description: 'Train PyTorch vision models with AutoTimm AutoTrainer: automatic LR and batch size tuning, mixed precision, and multi-GPU support.'
---

# Training

AutoTimm provides `AutoTrainer`, a configured PyTorch Lightning Trainer with sensible defaults and built-in support for auto-tuning, logging, and checkpointing.

## Training Workflow

```mermaid
graph TD
    A[Initialize Model & Data] --> B{Auto-Tuning?}
    B -->|Yes| C[Find LR & Batch Size]
    C --> D[Training Loop]
    B -->|No| D
    D --> E[Forward Pass → Loss]
    E --> F[Backward Pass → Update Weights]
    F --> G{Validation?}
    G -->|Yes| H[Compute Metrics → Log]
    H --> I{Best Metric?}
    I -->|Yes| J[Save Checkpoint]
    J --> K{More Epochs?}
    I -->|No| K
    G -->|No| K
    K -->|Yes| D
    K -->|No| L[Load Best → Test → Final Metrics]

    style A fill:#1565C0,stroke:#0D47A1
    style B fill:#FF9800,stroke:#F57C00
    style C fill:#1976D2,stroke:#1565C0
    style D fill:#1976D2,stroke:#1565C0
    style E fill:#1976D2,stroke:#1565C0
    style F fill:#1976D2,stroke:#1565C0
    style G fill:#FF9800,stroke:#F57C00
    style H fill:#1976D2,stroke:#1565C0
    style I fill:#FF9800,stroke:#F57C00
    style J fill:#1976D2,stroke:#1565C0
    style K fill:#FF9800,stroke:#F57C00
    style L fill:#4CAF50,stroke:#388E3C
```

## AutoTrainer

### Basic Training

```python
from autotimm import AutoTrainer

trainer = AutoTrainer(max_epochs=10)
trainer.fit(model, datamodule=data)
trainer.test(model, datamodule=data)
```

!!! tip "Automatic Compatibility Validation"
    `AutoTrainer.fit()` automatically runs `validate_compatibility(model, datamodule)` before training begins (and right after `datamodule.setup("fit")`), catching `num_classes` / `num_labels` and `ignore_index` mismatches early with an actionable `ValueError`. You can also call `autotimm.validate_compatibility(model, datamodule)` directly.

### Testing & Safe `ckpt_path="best"`

`AutoTrainer.test()` matches PyTorch Lightning's `Trainer.test()` signature (`model`, `dataloaders`, `ckpt_path="best"`, `verbose=True`, `datamodule=None`, `weights_only=None`):

- After `trainer.fit(...)`, `trainer.test(datamodule=data)` loads the best checkpoint recorded by `ModelCheckpoint`.
- If you pass a model to a fresh, unfitted `AutoTrainer` with default root directory and no explicit checkpoint directory, `ckpt_path="best"` safely falls back to the current model weights instead of silently loading a stale checkpoint from `./`.
- Pass `weights_only=True` or `False` to control PyTorch checkpoint deserialization when needed.

### With Checkpointing

Save the best model based on a metric:

```python
trainer = AutoTrainer(
    max_epochs=10,
    checkpoint_monitor="val/accuracy",
    checkpoint_mode="max",  # "max" for accuracy, "min" for loss
)
```

### GPU Training

```python
trainer = AutoTrainer(
    max_epochs=10,
    accelerator="gpu",
    devices=1,
)
```

### Mixed Precision

Speed up training with mixed precision:

```python
trainer = AutoTrainer(
    max_epochs=10,
    precision="bf16-mixed",  # or "16-mixed" for fp16
)
```

## Fast Development Run

Quickly test your code by running a single batch through training, validation, and testing:

```python
# Run 1 batch only (for debugging)
trainer = AutoTrainer(fast_dev_run=True)
trainer.fit(model, datamodule=data)

# Run N batches for more thorough testing
trainer = AutoTrainer(fast_dev_run=5)
trainer.fit(model, datamodule=data)
```

This is useful for:
- **Debugging**: Catch errors quickly without waiting for full epochs
- **Testing code changes**: Verify your model runs end-to-end
- **Development**: Iterate faster when building new features

## Auto-Tuning

### TunerConfig

Automatically find optimal learning rate and batch size:

```python
from autotimm import AutoTrainer, TunerConfig

trainer = AutoTrainer(
    max_epochs=10,
    tuner_config=TunerConfig(
        auto_lr=True,
        auto_batch_size=True,
        lr_find_kwargs={"min_lr": 1e-6, "max_lr": 1.0, "num_training": 100},
        batch_size_kwargs={"mode": "power", "init_val": 16},
    ),
)

trainer.fit(model, datamodule=data)  # Runs tuning before training
```

### LR Finding Only

```python
trainer = AutoTrainer(
    max_epochs=10,
    tuner_config=TunerConfig(
        auto_lr=True,
        auto_batch_size=False,
    ),
)
```

### TunerConfig Parameters

| Parameter | Description |
|-----------|-------------|
| `auto_lr` | Enable learning rate finder |
| `auto_batch_size` | Enable batch size finder (auto-disabled on CPU, MPS, and multi-GPU/DDP setups) |
| `lr_find_kwargs` | `min_lr`, `max_lr`, `num_training`, `mode`, `early_stop_threshold` |
| `batch_size_kwargs` | `mode` ("power" or "binsearch"), `steps_per_trial`, `init_val`, `max_trials` |

!!! note "Automatic Compatibility & Distributed Safety Checks"
    - **Multi-GPU / DDP batch size tuning**: Under default auto-tuning (`tuner_config=None` or `True`), `auto_batch_size` is automatically disabled on CPU, MPS, and multi-GPU/distributed (`ddp`, `devices > 1`, or `devices=[0, 1]`) setups where Lightning's `BatchSizeFinder` is unsupported. Passing an explicit `TunerConfig(auto_batch_size=True)` with multi-device/DDP emits a `UserWarning` and disables `auto_batch_size` automatically.
    - **`balanced_sampling=True` under DDP**: `AutoTrainer.fit()` emits a `UserWarning` when `datamodule.balanced_sampling=True` is combined with multi-GPU DDP (`world_size > 1` and `use_distributed_sampler=True`), since Lightning replaces `WeightedRandomSampler` with `DistributedSampler`.
    - **Model–DataModule compatibility**: `AutoTrainer.fit()` calls `validate_compatibility(model, datamodule)` to reject mismatched `num_classes`/`num_labels`, mismatched `ignore_index`, or pairing `ImageClassifier(multi_label=True)` with `ImageDataModule` (or `multi_label=False` with `MultiLabelImageDataModule`).
    - **Checkpoint fallback**: When `checkpoint_monitor="auto"` is used with a detection or instance-segmentation model that has no validation metrics configured (e.g. `metrics=[]`), `AutoTrainer` warns and falls back to monitoring `train/loss` (`mode="min"`).
    - **Checkpoint resume**: When resuming training with `trainer.fit(..., ckpt_path="...")`, auto-tuning is automatically skipped to preserve the resumed optimizer and schedule state.

## Multi-GPU Training

### Data Parallel (DDP)

```python
trainer = AutoTrainer(
    max_epochs=10,
    accelerator="gpu",
    devices=[0, 1],         # Device count (2), device list ([0, 1]), or "auto"
    strategy="ddp",         # Distributed Data Parallel
    precision="bf16-mixed",
)
```

### Multi-Node Training

```python
trainer = AutoTrainer(
    max_epochs=10,
    accelerator="gpu",
    devices=4,
    num_nodes=2,            # 2 nodes with 4 GPUs each
    strategy="ddp",
)
```

## Gradient Accumulation

Simulate larger batches on limited memory:

```python
trainer = AutoTrainer(
    max_epochs=10,
    accumulate_grad_batches=4,  # Effective batch = batch_size * 4
)
```

## Gradient Clipping

Prevent exploding gradients:

```python
trainer = AutoTrainer(
    max_epochs=10,
    gradient_clip_val=1.0,      # Clip to max norm of 1.0
)
```

## Validation Frequency

Control how often validation runs:

```python
# Every epoch (default)
trainer = AutoTrainer(max_epochs=10, val_check_interval=1.0)

# Every 500 steps
trainer = AutoTrainer(max_epochs=10, val_check_interval=500)

# Every 25% of an epoch
trainer = AutoTrainer(max_epochs=10, val_check_interval=0.25)
```

## Callbacks

Pass either a list of callbacks or a single `Callback` instance (caller lists are never mutated in place). AutoTimm also ships with `GradualUnfreezeCallback` for single-run progressive backbone unfreezing (see the [Transformers: Fine-Tuning & From Scratch Guide](../guides/transformer-training.md)):

```python
from autotimm import GradualUnfreezeCallback
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor

# Single callback
trainer = AutoTrainer(
    max_epochs=100,
    callbacks=EarlyStopping(monitor="val/loss", patience=10, mode="min"),
)

# Multiple callbacks (including progressive unfreezing)
trainer = AutoTrainer(
    max_epochs=100,
    callbacks=[
        GradualUnfreezeCallback(unfreeze_epoch=5, blocks_per_step=2, backbone_lr_mult=0.1),
        EarlyStopping(monitor="val/loss", patience=10, mode="min"),
        LearningRateMonitor(logging_interval="step"),
    ],
)
```

## Resume Training

Resume from a checkpoint (auto-tuning is automatically skipped on resume):

```python
trainer = AutoTrainer(max_epochs=20)
trainer.fit(model, datamodule=data, ckpt_path="path/to/checkpoint.ckpt")
```

## Full Training Example

```python
from autotimm import (
    AutoTrainer,
    ImageClassifier,
    ImageDataModule,
    LoggerConfig,
    LoggingConfig,
    MetricConfig,
    TunerConfig,
)
from pytorch_lightning.callbacks import EarlyStopping

# Data
data = ImageDataModule(
    data_dir="./data",
    dataset_name="CIFAR10",
    image_size=224,
    batch_size=64,
    num_workers=8,
)

# Metrics
metrics = [
    MetricConfig(
        name="accuracy",
        backend="torchmetrics",
        metric_class="Accuracy",
        params={"task": "multiclass"},
        stages=["train", "val", "test"],
        prog_bar=True,
    ),
]

# Model with enhanced logging
model = ImageClassifier(
    backbone="resnet50",
    num_classes=10,
    metrics=metrics,
    logging_config=LoggingConfig(
        log_learning_rate=True,
        log_gradient_norm=True,
    ),
)

# Trainer with all features
trainer = AutoTrainer(
    max_epochs=50,
    accelerator="gpu",
    devices=1,
    precision="bf16-mixed",
    logger=[LoggerConfig(backend="tensorboard", params={"save_dir": "logs"})],
    tuner_config=TunerConfig(auto_lr=True, auto_batch_size=False),
    checkpoint_monitor="val/accuracy",
    gradient_clip_val=1.0,
    callbacks=[EarlyStopping(monitor="val/loss", patience=10, mode="min")],
)

trainer.fit(model, datamodule=data)
trainer.test(model, datamodule=data)
```

## Optimizers and Schedulers

For the complete inventory of all 15 PyTorch optimizers, 23 `timm` optimizers, 21 dynamic schedulers, warmup options (`warmup_epochs`, `warmup_start_factor`), differential LRs (`backbone_lr_mult`, `layer_decay`), and custom optimizer/scheduler/metric examples (dotted dict, direct Python class, or factory callable), see [Metrics, Optimizers & LR Schedulers](optimizers-schedulers-metrics.md).

### Available Optimizers

AutoTimm supports all PyTorch and timm optimizers. Use `list_optimizers()` to discover available options:

```python
import autotimm as at  # recommended alias

# List all optimizers
optimizers = at.list_optimizers()
print("PyTorch optimizers:", optimizers["torch"])
print("Timm optimizers:", optimizers.get("timm", []))
```

**Common optimizers:**

- **AdamW** (recommended): `optimizer="adamw"`
- **SGD**: `optimizer="sgd"`
- **AdamP** (timm): `optimizer="adamp"`
- **LAMB** (timm): `optimizer="lamb"`

### Available Schedulers

Use `list_schedulers()` to discover available learning rate schedulers:

```python
# List all schedulers
schedulers = autotimm.list_schedulers()
print("PyTorch schedulers:", schedulers["torch"])
print("Timm schedulers:", schedulers.get("timm", []))
```

**Common schedulers and default step intervals:**

| Scheduler | Default `interval` | Notes |
|-----------|--------------------|-------|
| `cosine` | `"step"` | Smooth cosine decay across training steps |
| `onecycle` | `"step"` | Super-convergence per-step schedule |
| `step` | `"epoch"` | Decays LR every `step_size` epochs |
| `multistep` | `"epoch"` | Decays LR at `milestones` epochs |
| `exponential` | `"epoch"` | Multiplies LR by `gamma` each epoch |
| `plateau` | `"epoch"` | Reduces LR when monitored metric plateaus |
| `cosine_with_restarts` | `"epoch"` | Cosine annealing with warm restarts |

You can override the default interval for any scheduler with `scheduler_kwargs={"interval": "epoch"}` or `"step"`. Any PyTorch or timm scheduler name from `list_schedulers()` (e.g. `"cosineannealinglr"`, `"multisteplr"`, `"onecyclelr"`, `"reducelronplateau"`, `"steplr"`) is also supported.

### Using Custom Optimizers

```python
model = ImageClassifier(
    backbone="resnet50",
    num_classes=10,
    metrics=metrics,
    optimizer="adamw",  # or any optimizer from list_optimizers()
    lr=1e-3,
    weight_decay=1e-4,
)
```

### Using Custom Schedulers

```python
model = ImageClassifier(
    backbone="resnet50",
    num_classes=10,
    metrics=metrics,
    lr=1e-3,
    scheduler="cosineannealinglr",
    scheduler_kwargs={"T_max": 50, "eta_min": 1e-6},
)

# MultiStepLR scheduler
model = ImageClassifier(
    backbone="resnet50",
    num_classes=10,
    metrics=metrics,
    lr=1e-3,
    scheduler="multisteplr",
    scheduler_kwargs={"milestones": [30, 60, 90], "gamma": 0.1},
)
```

## Object Detection Training

Object detection models have different training requirements compared to classification models.

### Standard COCO Training

```python
from autotimm import AutoTrainer, DetectionDataModule, ObjectDetector, MetricConfig

# Data
data = DetectionDataModule(
    data_dir="./coco",
    image_size=640,
    batch_size=16,
    augmentation_preset="default",
)

# Metrics
metrics = [
    MetricConfig(
        name="mAP",
        backend="torchmetrics",
        metric_class="MeanAveragePrecision",
        params={"box_format": "xyxy", "iou_type": "bbox"},
        stages=["val", "test"],
        prog_bar=True,
    ),
]

# Model
model = ObjectDetector(
    backbone="resnet50",
    num_classes=80,
    metrics=metrics,
    lr=1e-4,
    scheduler="multistep",
    scheduler_kwargs={"milestones": [8, 11], "gamma": 0.1},
)

# Trainer - gradient clipping is important for detection
trainer = AutoTrainer(
    max_epochs=12,
    gradient_clip_val=1.0,
    checkpoint_monitor="val/map",
    checkpoint_mode="max",
)

trainer.fit(model, datamodule=data)
```

### Two-Phase Detection Training (Recommended)

For better results, train the detection head first, then fine-tune the entire model:

```python
# Phase 1: Train FPN and detection head only (3-5 epochs)
model = ObjectDetector(
    backbone="resnet50",
    num_classes=80,
    metrics=metrics,
    freeze_backbone=True,  # Freeze backbone
    lr=1e-3,               # Higher LR for head-only training
)

trainer_phase1 = AutoTrainer(max_epochs=3)
trainer_phase1.fit(model, datamodule=data)

# Phase 2: Fine-tune entire model (12 epochs)
for param in model.backbone.parameters():
    param.requires_grad = True

model._lr = 1e-4  # Lower LR for full model training

trainer_phase2 = AutoTrainer(
    max_epochs=12,
    gradient_clip_val=1.0,
    checkpoint_monitor="val/map",
    checkpoint_mode="max",
)
trainer_phase2.fit(model, datamodule=data)
```

### Transformer-Based Detection

For full fine-tuning strategies (`freeze_backbone`, `backbone_lr_mult`, `layer_decay`, `warmup_epochs`, `GradualUnfreezeCallback`) and from-scratch Vision Transformer recipes, see [Fine-Tuning & Training Vision Transformers](../guides/transformer-training.md).

When using Vision Transformers for detection:

```python
# Smaller batch size for transformers
data = DetectionDataModule(
    data_dir="./coco",
    image_size=640,
    batch_size=8,  # Reduced from 16
)

# Lower learning rate for transformers
model = ObjectDetector(
    backbone="swin_tiny_patch4_window7_224",
    num_classes=80,
    metrics=metrics,
    lr=1e-5,  # Lower LR than CNNs
    scheduler="cosine",
)

# Gradient clipping is even more important with transformers
trainer = AutoTrainer(
    max_epochs=12,
    gradient_clip_val=1.0,
    precision="bf16-mixed",  # Mixed precision helps with memory
)
```

### Detection Training Tips

**Batch Size:**

- CNNs: 16-32 (depends on GPU memory)
- Transformers: 4-16 (higher memory requirements)
- Use gradient accumulation if you need larger effective batch sizes

**Learning Rate:**

- CNN backbones: 1e-4 (standard)
- Transformer backbones: 1e-5 (lower)
- Frozen backbone (head-only): 1e-3 (higher)

**Gradient Clipping:**

- Always use `gradient_clip_val=1.0` for detection
- Prevents gradient explosions, especially with transformers

**Scheduler:**

- MultiStep: Standard for COCO (drop at 8 and 11 epochs for 12-epoch training)
- Cosine: Alternative that works well with transformers

**Image Size:**

- Standard: 640×640 for COCO
- Smaller objects: Try 800×800 or 1024×1024
- Faster training: 512×512

## Command-Line Interface

You can also train models from the command line without writing Python scripts. See the [CLI Guide](cli.md) for details.

```bash
# Train with a YAML config
autotimm fit --config config.yaml

# Override parameters from the command line
autotimm fit --config config.yaml --trainer.max_epochs 20 --model.init_args.lr 0.001

# Quick smoke test
autotimm fit --config config.yaml --trainer.fast_dev_run true
```

## Full Parameter Reference

```python
AutoTrainer(
    max_epochs=10,                  # Training epochs
    accelerator="auto",             # "auto", "gpu", "cpu", "tpu"
    devices="auto",                 # int, list[int] (e.g. [0, 1]), str, or "auto"
    precision=32,                   # 32, 16, "bf16-mixed", "16-mixed"
    logger=False,                   # LoggerManager, list of LoggerConfig, or False
    tuner_config=None,              # TunerConfig, True, False, or None (auto)
    checkpoint_monitor="auto",      # "auto" (task default), metric name, or None
    checkpoint_mode="min",          # "max" or "min" (ignored when monitor="auto")
    callbacks=None,                 # Single Callback or list of Lightning callbacks
    default_root_dir=".",           # Root directory for logs/checkpoints
    gradient_clip_val=None,         # Gradient clipping value
    accumulate_grad_batches=1,      # Gradient accumulation steps
    val_check_interval=1.0,         # Validation frequency
    enable_checkpointing=True,      # Save checkpoints
    fast_dev_run=False,             # True, False, or int (number of batches)
    seed=None,                      # Random seed for reproducibility (None to disable)
    json_progress=False,            # Enable JSON progress reporting
    json_progress_every_n_steps=10, # JSON progress reporting frequency
    json_progress_log_file=None,    # File path for JSON progress logs
    deterministic=False,            # Enable deterministic algorithms
    use_autotimm_seeding=False,     # Use AutoTimm's seed_everything() instead of Lightning's
    # ... any other pl.Trainer argument
)
```
