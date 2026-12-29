---
title: Metrics, Optimizers & LR Schedulers
description: Complete reference for all built-in and custom metrics, optimizers, and learning rate schedulers in AutoTimm, and how they integrate with task models, AutoTrainer, and CLI YAML configs.
---

# Metrics, Optimizers & LR Schedulers

This guide is the complete reference for configuring **metrics**, **optimizers**, and **learning rate schedulers** across all five AutoTimm task models (`ImageClassifier`, `ObjectDetector`, `SemanticSegmentor`, `InstanceSegmentor`, and `YOLOXDetector`), including every built-in option and every way to pass custom Python classes, callables, instances, or YAML configs.

---

## 1. How They Connect to `AutoTrainer`

Following PyTorch Lightning's design, **metrics, optimizers, and LR schedulers are configured on the Task model**, while **`AutoTrainer` orchestrates the training loop around them**:

```mermaid
graph LR
    subgraph Model["Task Model (LightningModule)"]
        M[metrics]
        O[optimizer / lr / backbone_lr_mult / layer_decay]
        S[scheduler / warmup_epochs]
    end
    subgraph Trainer["AutoTrainer"]
        V[validate_compatibility]
        T[TunerConfig auto_lr]
        C[checkpoint_monitor & mode]
        CB[Callbacks e.g. GradualUnfreezeCallback]
        GC[gradient_clip_val & precision]
    end
    Model --> Trainer
```

- **Upfront validation**: `AutoTrainer.fit()` automatically calls `validate_compatibility(model, datamodule)` before tuning and training to verify `num_classes`/`num_labels`, `ignore_index`, and single-label vs. multi-label (`ImageDataModule` vs. `MultiLabelImageDataModule`) match.
- **Auto LR tuning**: `TunerConfig(auto_lr=True, ...)` runs Lightning's LR finder before training and updates the model's learning rate before `configure_optimizers()` runs.
- **Checkpoint monitoring**: `AutoTrainer(checkpoint_monitor="auto")` monitors each task's primary logged metric automatically:
  - `ImageClassifier` & `SemanticSegmentor` → `val/loss` (`min`)
  - `ObjectDetector` & `YOLOXDetector` → `val/map` (`max`)
  - `InstanceSegmentor` → `val/mask_mAP_map` (`max`)
  - If a detection or instance-segmentation model has no validation metrics configured (e.g., `metrics=[]`), `checkpoint_monitor="auto"` warns and automatically falls back to `train/loss` (`min`).
  - Override explicitly with e.g. `checkpoint_monitor="val/accuracy", checkpoint_mode="max"` or `checkpoint_monitor="val/iou", checkpoint_mode="max"`.
- **Automatic conflict checks**:
  - `scheduler="plateau"` defaults to each task's primary validation metric (`val/loss` / `min` for classification & semantic segmentation; `val/map` / `max` for `ObjectDetector` & `YOLOXDetector`; `val/mask_mAP_map` / `max` for `InstanceSegmentor`).
  - Setting `warmup_epochs > 0` with `ReduceLROnPlateau` or `OneCycleLR` emits a `UserWarning` (since `ReduceLROnPlateau` cannot be wrapped in `SequentialLR` and `OneCycleLR` uses `pct_start` for warmup).
  - `ImageClassifier` validates compatibility between `multi_label`, `loss_fn` (`BCEWithLogitsLoss` requires `multi_label=True`), `label_smoothing`, `MetricConfig` `task` (`"multilabel"` vs `"multiclass"`/`"binary"`), and `log_confusion_matrix=True`.
- **Callbacks & stability**: Combine with `gradient_clip_val=1.0`, `precision="bf16-mixed"`, and callbacks such as `GradualUnfreezeCallback(...)` (choose either `GradualUnfreezeCallback` for progressive unfreezing or `layer_decay` for end-to-end layer-wise decay).

### Python Example

```python
from autotimm import (
    AutoTrainer,
    GradualUnfreezeCallback,
    ImageClassifier,
    ImageDataModule,
    TunerConfig,
)

data = ImageDataModule(data_dir="./data", dataset_name="CIFAR10", batch_size=64)

model = ImageClassifier(
    backbone="vit_small_patch16_224",
    num_classes=10,
    metrics="default",            # Configured on the model
    optimizer="adamw",            # Configured on the model
    lr=3e-4,
    weight_decay=0.05,
    scheduler="cosine",           # Configured on the model
    warmup_epochs=3,
)

trainer = AutoTrainer(
    max_epochs=20,
    precision="bf16-mixed",
    gradient_clip_val=1.0,
    tuner_config=TunerConfig(auto_lr=False, auto_batch_size=False),
    checkpoint_monitor="val/accuracy",  # Matches logged metric key
    checkpoint_mode="max",
    callbacks=[
        GradualUnfreezeCallback(
            unfreeze_epoch=3,
            blocks_per_step=2,
            backbone_lr_mult=0.1,
        )
    ],
)
trainer.fit(model, datamodule=data)
```

### CLI YAML Configuration

In CLI configs (`autotimm fit --config config.yaml`), model metrics, optimizer, and scheduler live under `model.init_args.*`, while trainer orchestration lives under `trainer.*`:

```yaml
model:
  class_path: autotimm.ImageClassifier
  init_args:
    backbone: resnet50
    num_classes: 10
    metrics: default
    optimizer: adamw
    lr: 0.001
    weight_decay: 0.01
    backbone_lr_mult: 0.1
    layer_decay: 0.75
    scheduler: cosine
    warmup_epochs: 3
    warmup_start_factor: 0.01

data:
  class_path: autotimm.ImageDataModule
  init_args:
    dataset_name: CIFAR10
    data_dir: ./data
    image_size: 224
    batch_size: 64

trainer:
  max_epochs: 20
  precision: bf16-mixed
  gradient_clip_val: 1.0
  checkpoint_monitor: val/accuracy
  checkpoint_mode: max
```

---

## 2. All Supported Metrics

### 2.1 `metrics="default"` Preset by Task

Pass `metrics="default"` to any task model for ready-to-use evaluation metrics:

| Task | Mode | Default Metrics | Stages | Logged Keys |
|------|------|-----------------|--------|-------------|
| `ImageClassifier` | Multi-class (`multi_label=False`) | `Accuracy(task="multiclass")` + `F1Score(task="multiclass", average="macro")` | `train`, `val`, `test` | `{stage}/accuracy`, `{stage}/f1` |
| `ImageClassifier` | Multi-label (`multi_label=True`) | `Accuracy(task="multilabel")` + `F1Score(task="multilabel", average="macro")` | `train`, `val`, `test` | `{stage}/accuracy`, `{stage}/f1` |
| `SemanticSegmentor` | Semantic segmentation | `JaccardIndex(task="multiclass", ignore_index=...)` | `val`, `test` | `val/iou`, `test/iou` |
| `ObjectDetector` | FCOS / YOLOX detection | `MeanAveragePrecision(box_format="xyxy", iou_type="bbox")` | `val`, `test` | `val/map`, `val/map_50`, `val/map_75`, ... |
| `YOLOXDetector` | Official YOLOX | `MeanAveragePrecision(box_format="xyxy", iou_type="bbox")` | `val`, `test` | `val/map`, `val/map_50`, `val/map_75`, ... |
| `InstanceSegmentor` | Instance segmentation | `MeanAveragePrecision(box_format="xyxy", iou_type="segm")` | `val`, `test` | `val/mask_mAP_map`, `val/mask_mAP_map_50`, ... |

### 2.2 `metrics=None` (Loss-Only / Inference-Only)

- On **`ImageClassifier`** and **`SemanticSegmentor`**, `metrics=None` disables metric computation so only loss (`train/loss`, `val/loss`, `test/loss`) is logged—ideal for fast inference-only instantiation or custom training loops.
- On **`ObjectDetector`**, **`YOLOXDetector`**, and **`InstanceSegmentor`** (which do not log a validation loss), omitting `metrics` (`metrics=None`) automatically enables the default mAP metric so `AutoTrainer`'s default `checkpoint_monitor="auto"` always has a valid validation metric to track.

### 2.3 All `torchmetrics` Metrics (`backend="torchmetrics"`)

`MetricManager` searches `torchmetrics`, `torchmetrics.classification`, `torchmetrics.detection`, and `torchmetrics.segmentation`, and automatically injects `num_classes` or `num_labels` only when the metric's constructor signature accepts it.

#### Classification Metrics

Generic task-parameterized classes (pass `params={"task": "multiclass" | "multilabel" | "binary", ...}`) **and** their concrete `Multiclass*`, `Multilabel*`, and `Binary*` variants from `torchmetrics.classification` are all supported:

| Metric Class | Concrete Variants (`Multiclass*` / `Multilabel*` / `Binary*`) | Notes |
|--------------|---------------------------------------------------------------|-------|
| `Accuracy` | `MulticlassAccuracy`, `MultilabelAccuracy`, `BinaryAccuracy` | Supports `top_k`, `average` |
| `F1Score` | `MulticlassF1Score`, `MultilabelF1Score`, `BinaryF1Score` | `average="macro"\|"micro"\|"weighted"\|"none"` |
| `FBetaScore` | `MulticlassFBetaScore`, `MultilabelFBetaScore`, `BinaryFBetaScore` | Set `beta` parameter |
| `Precision` | `MulticlassPrecision`, `MultilabelPrecision`, `BinaryPrecision` | `average` configurable |
| `Recall` | `MulticlassRecall`, `MultilabelRecall`, `BinaryRecall` | `average` configurable |
| `AUROC` | `MulticlassAUROC`, `MultilabelAUROC`, `BinaryAUROC` | Receives probabilities automatically in `ImageClassifier` |
| `AveragePrecision` | `MulticlassAveragePrecision`, `MultilabelAveragePrecision`, `BinaryAveragePrecision` | Receives probabilities automatically in `ImageClassifier` |
| `CohenKappa` | `MulticlassCohenKappa`, `BinaryCohenKappa` | Inter-rater agreement |
| `MatthewsCorrCoef` | `MulticlassMatthewsCorrCoef`, `BinaryMatthewsCorrCoef` | Balanced correlation for imbalanced data |
| `Specificity` | `MulticlassSpecificity`, `MultilabelSpecificity`, `BinarySpecificity` | True negative rate |
| `HammingDistance` | `MulticlassHammingDistance`, `MultilabelHammingDistance`, `BinaryHammingDistance` | Fraction of wrong labels |
| `CalibrationError` | `MulticlassCalibrationError`, `BinaryCalibrationError` | Receives probabilities automatically |
| `ConfusionMatrix` | `MulticlassConfusionMatrix`, `MultilabelConfusionMatrix`, `BinaryConfusionMatrix` | Matrix output |
| `JaccardIndex` | `MulticlassJaccardIndex`, `MultilabelJaccardIndex`, `BinaryJaccardIndex` | IoU |
| `StatScores` | `MulticlassStatScores`, `MultilabelStatScores`, `BinaryStatScores` | TP, FP, TN, FN |
| `ROC` | `MulticlassROC`, `MultilabelROC`, `BinaryROC` | Receives probabilities automatically |
| `PrecisionRecallCurve` | `MulticlassPrecisionRecallCurve`, `MultilabelPrecisionRecallCurve`, `BinaryPrecisionRecallCurve` | Receives probabilities automatically |

!!! info "Automatic Probability Routing & Signature-Aware Injection"
    - In `ImageClassifier`, probability and ranking metrics (`AUROC`, `AveragePrecision`, `CalibrationError`, `ROC`, `PrecisionRecallCurve`, `MultilabelRankingAveragePrecision`, `MultilabelRankingLoss`, `MultilabelCoverageError`, and their `Binary*`/`Multiclass*`/`Multilabel*` variants) automatically receive **probabilities** (`softmax` for multi-class, `sigmoid` for multi-label) instead of hard class predictions.
    - `MetricManager` inspects each metric's constructor signature so `Multiclass*` receives `num_classes`, `Multilabel*` receives `num_labels`, and metrics that accept neither (such as `MeanAveragePrecision`) do not receive unexpected kwargs.

#### Detection Metrics (`torchmetrics.detection`)

| Metric Class | Description |
|--------------|-------------|
| `MeanAveragePrecision` | COCO-style `map`, `map_50`, `map_75`, `mar_100` (`iou_type="bbox"` or `"segm"`) |
| `IntersectionOverUnion` | Pairwise box IoU |
| `GeneralizedIntersectionOverUnion` | Generalized IoU (GIoU) |
| `CompleteIntersectionOverUnion` | Complete IoU (CIoU) |
| `DistanceIntersectionOverUnion` | Distance IoU (DIoU) |
| `PanopticQuality` | Panoptic segmentation quality |
| `ModifiedPanopticQuality` | Modified panoptic quality |

#### Segmentation Metrics (`torchmetrics.segmentation` & `JaccardIndex`)

| Metric Class | Description |
|--------------|-------------|
| `JaccardIndex` | Multiclass / binary IoU (supports `ignore_index` and `average`) |
| `MeanIoU` | Mean Intersection-over-Union (`torchmetrics.segmentation`) |
| `DiceScore` | Sørensen–Dice coefficient (`torchmetrics.segmentation`) |
| `GeneralizedDiceScore` | Class-frequency weighted Dice (`torchmetrics.segmentation`) |
| `HausdorffDistance` | Boundary distance metric (`torchmetrics.segmentation`) |

### 2.4 Custom Metrics (`backend="custom"`)

AutoTimm supports **all 4 ways** to pass custom metrics through `MetricConfig(backend="custom", ...)`:

1. **Dotted import path string** — YAML/CLI and checkpoint-friendly.
2. **Direct Python class** — pass your `torchmetrics.Metric` / `nn.Module` subclass directly.
3. **Factory callable** — e.g., a function or `lambda` returning a metric module.
4. **Pre-instantiated `torch.nn.Module` / `torchmetrics.Metric`** — automatically **deep-copied per stage** so `train`, `val`, and `test` maintain isolated states.

#### Complete Custom `torchmetrics.Metric` Example

```python
import torch
import torchmetrics
from autotimm import ImageClassifier, MetricConfig


class BalancedAccuracy(torchmetrics.Metric):
    """Macro-averaged per-class recall (balanced accuracy)."""

    def __init__(self, num_classes: int):
        super().__init__()
        self.num_classes = num_classes
        self.add_state("tp", default=torch.zeros(num_classes), dist_reduce_fx="sum")
        self.add_state("total", default=torch.zeros(num_classes), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        for c in range(self.num_classes):
            mask = target == c
            self.total[c] += mask.sum()
            self.tp[c] += ((preds == c) & mask).sum()

    def compute(self) -> torch.Tensor:
        valid = self.total > 0
        if not valid.any():
            return torch.tensor(0.0, device=self.tp.device)
        return (self.tp[valid] / self.total[valid]).mean()


metrics = [
    # 1. Dotted import path (best for YAML / CLI configs)
    MetricConfig(
        name="bal_acc_path",
        backend="custom",
        metric_class="mypkg.metrics.BalancedAccuracy",
        params={},  # num_classes auto-injected
        stages=["val", "test"],
    ),
    # 2. Direct Python class
    MetricConfig(
        name="bal_acc_cls",
        backend="custom",
        metric_class=BalancedAccuracy,
        params={},  # num_classes auto-injected
        stages=["val", "test"],
        prog_bar=True,
    ),
    # 3. Factory callable
    MetricConfig(
        name="bal_acc_fn",
        backend="custom",
        metric_class=lambda num_classes: BalancedAccuracy(num_classes=num_classes),
        stages=["val"],
    ),
    # 4. Pre-instantiated Module / Metric (deep-copied per stage automatically)
    MetricConfig(
        name="bal_acc_inst",
        backend="custom",
        metric_class=BalancedAccuracy(num_classes=10),
        stages=["train", "val", "test"],
    ),
]

model = ImageClassifier(backbone="resnet18", num_classes=10, metrics=metrics)
```

---

## 3. All Supported Optimizers (`list_optimizers()`)

Discover every optimizer available in your environment programmatically:

```python
import autotimm as at

opts = at.list_optimizers()
print("PyTorch:", opts["torch"])
print("timm:", opts.get("timm", []))
```

### 3.1 All PyTorch (`torch.optim`) Optimizers (15)

| Optimizer Name | PyTorch Class | Typical Use Case |
|----------------|---------------|------------------|
| `adamw` | `torch.optim.AdamW` | Default for CNNs and Vision Transformers (decoupled weight decay) |
| `adam` | `torch.optim.Adam` | General-purpose adaptive optimizer |
| `sgd` | `torch.optim.SGD` | Classic CNN / YOLOX training (pass `optimizer_kwargs={"momentum": 0.9, "nesterov": True}`) |
| `rmsprop` | `torch.optim.RMSprop` | EfficientNet / MobileNet training |
| `radam` | `torch.optim.RAdam` | Rectified Adam (reduces early variance) |
| `nadam` | `torch.optim.NAdam` | Nesterov-accelerated Adam |
| `adagrad` | `torch.optim.Adagrad` | Sparse features / embeddings |
| `adadelta` | `torch.optim.Adadelta` | Adaptive per-dimension learning rate |
| `adamax` | `torch.optim.Adamax` | Infinity-norm variant of Adam |
| `asgd` | `torch.optim.ASGD` | Averaged SGD |
| `lbfgs` | `torch.optim.LBFGS` | Quasi-Newton optimization (requires closure) |
| `adafactor` | `torch.optim.Adafactor` | Memory-efficient factored second moments |
| `muon` | `torch.optim.Muon` | Momentum orthogonalized by Newton-Schulz (PyTorch 2.x) |
| `rprop` | `torch.optim.Rprop` | Resilient backpropagation |
| `sparseadam` | `torch.optim.SparseAdam` | Sparse tensor updates |

### 3.2 All `timm.optim` Optimizers (23)

All `timm.optim` optimizers are resolved automatically by lowercase name:

| Optimizer Name | Notes |
|----------------|-------|
| `adamp` | Adam with projected momentum (great for ViT & ResNet) |
| `sgdp` | SGD with projected momentum |
| `lamb` | Layer-wise Adaptive Moments for large-batch training |
| `lars` | Layer-wise Adaptive Rate Scaling for large-batch SGD |
| `lion` | Evolved Sign Momentum (memory-efficient, use ~3–10× smaller `lr`, larger `weight_decay`) |
| `adan` | Adaptive Nesterov Momentum |
| `adopt` | Modified Adam with optimal convergence guarantees |
| `adabelief` | Adapts step size according to belief in observed gradients |
| `adafactor` | timm Adafactor implementation |
| `adafactorbigvision` | Big Vision Adafactor recipe (used for ViT / SigLIP) |
| `adahessian` | Second-order Hessian-diagonal optimizer |
| `adamwlegacy` | Legacy AdamW variant |
| `laprop` | Separating momentum and adaptivity |
| `lookahead` | Meta-optimizer wrapping fast/slow weights |
| `madgrad` | Momentumized, adaptive, dual-averaged gradient method |
| `mars` | Variance-reduced adaptive optimizer |
| `muon` | timm Muon implementation |
| `nadamlegacy` | Legacy NAdam variant |
| `nadamw` | NAdam with decoupled weight decay |
| `nvnovograd` | NVIDIA NovoGrad (layer-wise normalized gradients) |
| `radamlegacy` | Legacy RAdam variant |
| `rmsproptf` | TensorFlow-style RMSprop (used for EfficientNet recipes) |
| `sgdw` | SGD with decoupled weight decay |

### 3.3 Optimizer Kwargs, Differential LRs & Layer Decay

Pass extra keyword arguments via `optimizer_kwargs`, and optionally scale backbone learning rates with `backbone_lr_mult` and `layer_decay` (see [Fine-Tuning & Training Vision Transformers](../guides/transformer-training.md) for details):

```python
from autotimm import ImageClassifier

model = ImageClassifier(
    backbone="vit_base_patch16_224",
    num_classes=100,
    optimizer="adamw",
    lr=5e-4,
    weight_decay=0.05,
    optimizer_kwargs={"betas": (0.9, 0.999), "eps": 1e-8},
    backbone_lr_mult=0.1,
    layer_decay=0.75,
    metrics="default",
)
```

### 3.4 Custom Optimizers (All 3 Ways)

Every task model accepts custom optimizers in **3 ways**:

1. **Dotted dict** (`{"class": "mypkg.optim.MyOptimizer", "params": {...}}`) — YAML/CLI and checkpoint-friendly.
2. **Direct Python class** (`optimizer=MyOptimizer`, with extra args in `optimizer_kwargs`).
3. **Factory callable** (`optimizer=lambda params: MyOptimizer(params, lr=1e-3)`).

#### Complete Custom `torch.optim.Optimizer` Example

```python
import torch
from autotimm import ImageClassifier


class ClippedSGD(torch.optim.Optimizer):
    """Minimal custom SGD optimizer with per-step gradient value clamping."""

    def __init__(self, params, lr: float = 1e-3, weight_decay: float = 0.0, clip_val: float = 1.0):
        defaults = {"lr": lr, "weight_decay": weight_decay, "clip_val": clip_val}
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            clip = group["clip_val"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.clamp(-clip, clip)
                if wd != 0:
                    grad = grad.add(p, alpha=wd)
                p.add_(grad, alpha=-lr)
        return loss


# Way 1: Dotted dict (YAML / CLI & checkpoint-friendly)
model_dict = ImageClassifier(
    backbone="resnet18",
    num_classes=10,
    optimizer={
        "class": "mypkg.optim.ClippedSGD",
        "params": {"clip_val": 0.5},
    },
    lr=1e-2,
    weight_decay=1e-4,
)

# Way 2: Direct Python class
model_cls = ImageClassifier(
    backbone="resnet18",
    num_classes=10,
    optimizer=ClippedSGD,
    lr=1e-2,
    weight_decay=1e-4,
    optimizer_kwargs={"clip_val": 0.5},
)

# Way 3: Factory callable
model_fn = ImageClassifier(
    backbone="resnet18",
    num_classes=10,
    optimizer=lambda params: ClippedSGD(params, lr=1e-2, weight_decay=1e-4, clip_val=0.5),
)
```

**CLI YAML (Dotted Dict):**

```yaml
model:
  class_path: autotimm.ImageClassifier
  init_args:
    backbone: resnet18
    num_classes: 10
    lr: 0.01
    weight_decay: 0.0001
    optimizer:
      class: mypkg.optim.ClippedSGD
      params:
        clip_val: 0.5
```

---

## 4. All Supported LR Schedulers (`list_schedulers()`)

Discover every scheduler available in your environment programmatically:

```python
import autotimm as at

scheds = at.list_schedulers()
print("PyTorch:", scheds["torch"])
print("timm:", scheds.get("timm", []))
```

### 4.1 Built-in Shortcuts & Default `interval`

| Shortcut | Underlying Class | Default `interval` | Key `scheduler_kwargs` |
|----------|------------------|--------------------|------------------------|
| `cosine` | `torch.optim.lr_scheduler.CosineAnnealingLR` | `"step"` *(epoch on `YOLOXDetector`)* | `T_max`, `eta_min` |
| `onecycle` | `torch.optim.lr_scheduler.OneCycleLR` | `"step"` | `max_lr`, `total_steps`, `pct_start`, `div_factor` |
| `step` | `torch.optim.lr_scheduler.StepLR` | `"epoch"` | `step_size` (default `30`), `gamma` (default `0.1`) |
| `multistep` | `torch.optim.lr_scheduler.MultiStepLR` | `"epoch"` | `milestones` (default `[30, 60, 90]`), `gamma` (default `0.1`) |
| `exponential` | `torch.optim.lr_scheduler.ExponentialLR` | `"epoch"` | `gamma` (default `0.95`) |
| `linear` | `torch.optim.lr_scheduler.LinearLR` | `"epoch"` | `start_factor`, `end_factor`, `total_iters` |
| `polynomial` | `torch.optim.lr_scheduler.PolynomialLR` | `"epoch"` | `total_iters`, `power` |
| `plateau` | `torch.optim.lr_scheduler.ReduceLROnPlateau` | `"epoch"` | `monitor` (`"val/loss"` or `"val/map"`), `mode`, `factor`, `patience` |
| `cosine_with_restarts` | `timm.scheduler.CosineLRScheduler` | `"epoch"` | `t_initial`, `cycle_limit`, `cycle_mul`, `lr_min`, `warmup_t` |
| `yolox` | `YOLOXLRScheduler` (`YOLOXDetector` only) | `"epoch"` | `total_epochs`, `warmup_epochs`, `no_aug_epochs`, `min_lr_ratio`, `scheduler_type` |
| `None` / `"none"` | No scheduler (constant LR) | — | — |

### 4.2 Dynamic `torch.optim.lr_scheduler` (15) & `timm.scheduler` (6) Classes

In addition to the built-in shortcuts above, you can pass **any** PyTorch or timm scheduler class by its lowercase name (matching `list_schedulers()`):

- **PyTorch (`torch.optim.lr_scheduler`, 15 classes):**
  `chainedscheduler`, `constantlr`, `cosineannealinglr`, `cosineannealingwarmrestarts`, `cycliclr`, `exponentiallr`, `lambdalr`, `linearlr`, `multiplicativelr`, `multisteplr`, `onecyclelr`, `polynomiallr`, `reducelronplateau`, `sequentiallr`, `steplr`
- **timm (`timm.scheduler`, 6 classes):**
  `cosinelrscheduler`, `multisteplrscheduler`, `plateaulrscheduler`, `polylrscheduler`, `steplrscheduler`, `tanhlrscheduler`

```python
from autotimm import ImageClassifier

# Dynamic PyTorch scheduler by lowercase class name
model = ImageClassifier(
    backbone="resnet50",
    num_classes=10,
    scheduler="cosineannealingwarmrestarts",
    scheduler_kwargs={"T_0": 10, "T_mult": 2, "eta_min": 1e-6, "interval": "epoch"},
)

# Dynamic timm scheduler by lowercase class name
model_timm = ImageClassifier(
    backbone="vit_small_patch16_224",
    num_classes=10,
    scheduler="tanhlrscheduler",
    scheduler_kwargs={"t_initial": 50, "lr_min": 1e-6, "interval": "epoch"},
)
```

### 4.3 Built-in Warmup & `scheduler_kwargs` Control Keys

All task models support linear warmup and Lightning scheduler control keys inside `scheduler_kwargs`:

- **`warmup_epochs`** (`int`, default `0`): Linearly warms up LR for `warmup_epochs` epochs before handing off to the main scheduler.
- **`warmup_start_factor`** (`float`, default `0.01`): Initial LR multiplier at the start of warmup, in `(0.0, 1.0]`.
- **`interval`**: Override stepping cadence with `"step"` or `"epoch"`.
- **`frequency`**: Step every `N` intervals (default `1`).
- **`monitor`**: Metric key watched by metric-based schedulers such as `plateau` (e.g., `"val/loss"`, `"val/accuracy"`, `"val/map"`).

```python
model = ImageClassifier(
    backbone="swin_tiny_patch4_window7_224",
    num_classes=10,
    lr=3e-4,
    scheduler="cosine",
    warmup_epochs=5,
    warmup_start_factor=0.01,
    scheduler_kwargs={
        "eta_min": 1e-6,
        "interval": "step",
        "frequency": 1,
    },
)
```

### 4.4 Custom Schedulers (All 3 Ways)

Every task model accepts custom LR schedulers in **3 ways**:

1. **Dotted dict** (`{"class": "mypkg.sched.MyScheduler", "params": {...}}`) — YAML/CLI and checkpoint-friendly.
2. **Direct Python class** (`scheduler=MyScheduler`, with kwargs + optional `interval`/`frequency`/`monitor` in `scheduler_kwargs`).
3. **Factory callable** (`scheduler=lambda opt: MyScheduler(opt, ...)`).

#### Complete Custom `_LRScheduler` Example

```python
import math
from torch.optim.lr_scheduler import LRScheduler
from autotimm import ImageClassifier


class InverseSqrtLR(LRScheduler):
    """Inverse square-root decay after a linear warmup."""

    def __init__(self, optimizer, warmup_steps: int = 5, last_epoch: int = -1):
        self.warmup_steps = max(warmup_steps, 1)
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        step = max(self.last_epoch, 1)
        if step < self.warmup_steps:
            scale = step / self.warmup_steps
        else:
            scale = math.sqrt(self.warmup_steps / step)
        return [base_lr * scale for base_lr in self.base_lrs]


# Way 1: Dotted dict (YAML / CLI & checkpoint-friendly)
model_dict = ImageClassifier(
    backbone="resnet18",
    num_classes=10,
    scheduler={
        "class": "mypkg.sched.InverseSqrtLR",
        "params": {"warmup_steps": 5},
    },
    scheduler_kwargs={"interval": "epoch"},
)

# Way 2: Direct Python class
model_cls = ImageClassifier(
    backbone="resnet18",
    num_classes=10,
    scheduler=InverseSqrtLR,
    scheduler_kwargs={"warmup_steps": 5, "interval": "epoch"},
)

# Way 3: Factory callable
model_fn = ImageClassifier(
    backbone="resnet18",
    num_classes=10,
    scheduler=lambda opt: InverseSqrtLR(opt, warmup_steps=5),
    scheduler_kwargs={"interval": "epoch"},
)
```

**CLI YAML (Dotted Dict):**

```yaml
model:
  class_path: autotimm.ImageClassifier
  init_args:
    backbone: resnet18
    num_classes: 10
    scheduler:
      class: mypkg.sched.InverseSqrtLR
      params:
        warmup_steps: 5
    scheduler_kwargs:
      interval: epoch
```

---

## See Also

- [Fine-Tuning & Training Vision Transformers](../guides/transformer-training.md) — `freeze_backbone`, `backbone_lr_mult`, `layer_decay`, `warmup_epochs`, `GradualUnfreezeCallback`, and from-scratch ViT recipes
- [Training Guide](training.md) — `AutoTrainer`, auto-tuning, mixed precision, and DDP
- [Metrics Guide](../evaluation/metrics.md) — Deep dive into `MetricConfig`, `MetricManager`, and `LoggingConfig`
- [CLI Guide](cli.md) — Running YAML configs with `autotimm fit`
- [Utilities API Reference](../../api/utils.md) — `list_optimizers()` and `list_schedulers()`
