---
title: Fine-Tuning & Training Vision Transformers
description: Complete guide to fine-tuning pretrained Vision Transformers (ViT, DeiT, Swin, EVA-02, DINOv2, BEiT, SigLIP) without catastrophic forgetting and training Vision Transformers from scratch in AutoTimm.
---

# Fine-Tuning & Training Vision Transformers

Vision Transformers (ViTs) behave differently from convolutional networks during both transfer learning and training from scratch. Without careful learning-rate scheduling, warmup, and regularization, fine-tuning a pretrained ViT can overwrite its pretrained representations (**catastrophic forgetting**), while training a ViT from scratch can diverge or severely overfit.

AutoTimm provides first-class primitives across **all five vision tasks** (`ImageClassifier`, `ObjectDetector`, `SemanticSegmentor`, `InstanceSegmentor`, and `YOLOXDetector`) to handle both workflows cleanly.

---

## Overview — How Transformers Work in AutoTimm

### Supported Transformer Backbones

AutoTimm loads Vision Transformers directly from `timm` and the Hugging Face Hub (`"hf-hub:timm/..."` or `"timm/..."`):

| Family | Example Backbone Names | Typical Tasks |
|--------|------------------------|---------------|
| **ViT** | `vit_tiny_patch16_224`, `vit_small_patch16_224`, `vit_base_patch16_224`, `vit_large_patch16_224` | Image Classification |
| **DeiT** | `deit_small_patch16_224`, `deit_base_patch16_224`, `deit3_base_patch16_224` | Image Classification (data-efficient) |
| **Swin** | `swin_tiny_patch4_window7_224`, `swin_small_patch4_window7_224`, `swin_base_patch4_window7_224` | Classification, Detection, Segmentation |
| **EVA-02** | `eva02_tiny_patch14_224`, `eva02_base_patch14_448.mim_in22k_ft_in22k_in1k` | High-accuracy Classification |
| **DINOv2** | `vit_small_patch14_dinov2.lvd142m`, `vit_base_patch14_dinov2.lvd142m` | Self-supervised Transfer Learning |
| **BEiT** | `beit_base_patch16_224`, `beitv2_base_patch16_224` | Masked Image Modeling Transfer |
| **SigLIP** | `vit_base_patch16_siglip_224`, `vit_so400m_patch14_siglip_384` | Strong Vision-Language Features |
| **Hierarchical Hybrids** | `pvt_v2_b2`, `maxvit_tiny_tf_224`, `coatnet_0_rw_224` | Classification, Detection, Segmentation |
| **Hugging Face Hub** | `hf-hub:timm/vit_base_patch16_224.augreg2_in21k_ft_in1k`, `timm/swin_tiny_patch4_window7_224` | Any supported task |

Discover pretrained transformer backbones programmatically:

```python
import autotimm as at

print(at.list_backbones("*vit*", pretrained_only=True)[:10])
print(at.list_backbones("*swin*", pretrained_only=True)[:10])
print(at.list_backbones("*dinov2*", pretrained_only=True))
```

### Classification vs. Dense Prediction Tasks

- **Image Classification (`ImageClassifier`)** works with **any** transformer backbone—both isotropic patch transformers (`vit_*`, `deit_*`, `eva02_*`, `dinov2`, `beit_*`, `siglip`) and hierarchical transformers (`swin_*`, `pvt_v2_*`, `maxvit_*`, `coatnet_*`).
- **Dense Tasks (`ObjectDetector`, `SemanticSegmentor`, `InstanceSegmentor`)** require multi-scale spatial feature maps (`features_only=True`). Use **hierarchical 4-stage transformers** such as `swin_tiny_patch4_window7_224`, `pvt_v2_*`, `maxvit_*`, or `coatnet_*`.
  - AutoTimm automatically detects 4-stage backbones in `ObjectDetector` and `InstanceSegmentor` and adapts `out_indices` from `(2, 3, 4)` to `(1, 2, 3)` (strides 8, 16, 32) without extra configuration, while still respecting any explicit `FeatureBackboneConfig.out_indices`.

### Automatic Backbone-Specific Preprocessing

Many Vision Transformers (such as ViT, DeiT, BEiT, and SigLIP) were pretrained with `(0.5, 0.5, 0.5)` mean/std, bicubic interpolation, and custom `crop_pct` rather than standard ImageNet statistics. Enable `TransformConfig(use_timm_config=True)` so both your DataModule and model `preprocess()` / `predict()` match the backbone automatically:

```python
from autotimm import ImageClassifier, ImageDataModule, TransformConfig

transform_cfg = TransformConfig(
    preset="randaugment",
    image_size=224,
    use_timm_config=True,  # Automatically resolves (0.5, 0.5, 0.5), interpolation, crop_pct
)

data = ImageDataModule(
    data_dir="./dataset",
    backbone="vit_base_patch16_224",
    transform_config=transform_cfg,
    batch_size=32,
)

model = ImageClassifier(
    backbone="vit_base_patch16_224",
    num_classes=10,
    transform_config=transform_cfg,
    metrics="default",
)
```

!!! note "Using Hugging Face `transformers` Models Directly"
    If you prefer models from the Hugging Face `transformers` library (`ViTModel`, `SwinModel`, `RTDetrForObjectDetection`, etc.) instead of `timm`, you can wrap them in a custom `LightningModule` and train them with `AutoTrainer` and AutoTimm DataModules. See the [HuggingFace Transformers Integration Guide](../integration/huggingface-transformers-integration.md).

---

## Part 1 — Fine-Tuning Pretrained Transformers (Preventing Catastrophic Forgetting)

When fine-tuning a pretrained transformer on a downstream dataset, the newly initialized task head produces large, noisy gradients in early epochs. Propagating those gradients directly into pretrained attention layers with a high learning rate destroys pretrained features.

AutoTimm gives you five complementary tools to prevent catastrophic forgetting:

1. **Backbone freezing** (`freeze_backbone=True`)
2. **Differential learning rates** (`backbone_lr_mult`)
3. **Layer-wise learning rate decay** (`layer_decay`)
4. **Built-in linear LR warmup** (`warmup_epochs`, `warmup_start_factor`)
5. **Single-run progressive unfreezing** (`GradualUnfreezeCallback`)

---

### 1. Backbone Freezing (`freeze_backbone=True`)

All five task classes (`ImageClassifier`, `ObjectDetector`, `SemanticSegmentor`, `InstanceSegmentor`, and `YOLOXDetector`) inherit `BackboneFreezeMixin`. Setting `freeze_backbone=True`:

- Sets `param.requires_grad = False` on every backbone parameter so the optimizer never updates it.
- Pins `backbone.eval()` even when `model.train()` is called, preventing BatchNorm running statistics from drifting and disabling dropout / stochastic depth in the frozen backbone.

You can toggle the frozen state at any point between `trainer.fit()` calls:

```python
from autotimm import ImageClassifier

model = ImageClassifier(
    backbone="vit_base_patch16_224",
    num_classes=10,
    freeze_backbone=True,  # Freeze backbone & pin backbone.eval()
    lr=1e-2,
    metrics="default",
)

print(model.freeze_backbone)  # True

# Unfreeze later (three equivalent ways)
model.unfreeze_backbone()
# model.set_backbone_frozen(False)
# model.freeze_backbone = False
```

---

### 2. Two-Phase Fine-Tuning (Linear Probe → Full Fine-Tune)

The classic two-phase workflow warms up the new task head with the backbone frozen, then unfreezes the backbone at a much lower learning rate:

```python
from autotimm import (
    AutoTrainer,
    BackboneConfig,
    ImageClassifier,
    ImageDataModule,
    TransformConfig,
)

transform_cfg = TransformConfig(
    preset="randaugment",
    image_size=224,
    use_timm_config=True,
)
backbone_cfg = BackboneConfig(
    model_name="vit_base_patch16_224",
    pretrained=True,
    drop_path_rate=0.1,
)

data = ImageDataModule(
    data_dir="./dataset",
    backbone="vit_base_patch16_224",
    transform_config=transform_cfg,
    batch_size=32,
)
data.setup("fit")

# Phase 1: Linear probe (head only, frozen backbone)
model = ImageClassifier(
    backbone=backbone_cfg,
    num_classes=data.num_classes,
    metrics="default",
    transform_config=transform_cfg,
    freeze_backbone=True,
    lr=1e-2,
    scheduler="cosine",
    compile_model="auto",
)

trainer_phase1 = AutoTrainer(
    max_epochs=5,
    precision="bf16-mixed",
    tuner_config=False,
    checkpoint_monitor="val/accuracy",
    checkpoint_mode="max",
)
trainer_phase1.fit(model, datamodule=data)

# Phase 2: Full fine-tuning with conservative LR + warmup + layer decay
model.unfreeze_backbone()
model._lr = 1e-4

trainer_phase2 = AutoTrainer(
    max_epochs=20,
    precision="bf16-mixed",
    gradient_clip_val=1.0,
    tuner_config=False,
    checkpoint_monitor="val/accuracy",
    checkpoint_mode="max",
)
trainer_phase2.fit(model, datamodule=data)
trainer_phase2.test(model, datamodule=data)
```

---

### 3. Differential Learning Rates (`backbone_lr_mult`)

Train the task head / neck at `lr` while updating the pretrained backbone at `lr * backbone_lr_mult`. Supported on **all 5 tasks**:

```python
from autotimm import ImageClassifier, ObjectDetector

# Classification: head trains at 1e-3, ViT backbone trains at 1e-4
clf = ImageClassifier(
    backbone="vit_base_patch16_224",
    num_classes=20,
    lr=1e-3,
    backbone_lr_mult=0.1,
    warmup_epochs=3,
    metrics="default",
)

# Detection: FPN + head train at 2e-4, Swin backbone trains at 2e-5
det = ObjectDetector(
    backbone="swin_tiny_patch4_window7_224",
    num_classes=80,
    lr=2e-4,
    backbone_lr_mult=0.1,
    warmup_epochs=2,
    metrics="default",
)
```

---

### 4. Layer-wise Learning Rate Decay (`layer_decay`)

Lower layers of a Vision Transformer capture general visual primitives (edges, textures, spatial geometry), while deeper layers adapt more strongly to the target task. Setting `layer_decay` (in `(0.0, 1.0]`, typically `0.65`–`0.85`) decays the learning rate exponentially from the task head down to the patch embeddings:

$$\text{lr}(\ell) = \text{lr}_{\text{base}} \times \text{backbone\_lr\_mult} \times \text{layer\_decay}^{(\ell_{\text{head}} - \ell)}$$

AutoTimm automatically maps parameter names to layer depths across architectures:

| Architecture Family | Layer `0` (Smallest LR) | Intermediate Layers `1 .. N` | Head Layer `N + 1` (Full `lr`) |
|---------------------|-------------------------|------------------------------|--------------------------------|
| **ViT / DeiT / EVA / DINOv2 / BEiT** | `patch_embed`, `cls_token`, `pos_embed`, `reg_token`, `dist_token` | `blocks.0` → layer `1`, ..., `blocks.(N-1)` → layer `N` (final `norm` at layer `N`) | Task head / neck |
| **Swin / ConvNeXt / PVT / MaxViT** | `patch_embed` / `stem` / `absolute_pos_embed` | Per-block or per-stage across `layers.*` / `stages.*` (including `features_only=True` `layers_0` / `stages_0`) | FPN / decoder / head |
| **ResNet** | `conv1`, `bn1` | `layer1` → `1`, `layer2` → `2`, `layer3` → `3`, `layer4` → `4` | Task head / neck |
| **CSPDarknet (YOLOX)** | `stem` | `dark2` → `1`, `dark3` → `2`, `dark4` → `3`, `dark5` → `4` | PAFPN neck + YOLOX head |

Additionally, whenever `layer_decay` is enabled, AutoTimm automatically sets **`weight_decay=0.0`** on:

- All biases (`*.bias`)
- All 1D parameters (LayerNorm / BatchNorm weights)
- Token and position embeddings (`cls_token`, `pos_embed`, `dist_token`, `reg_token`, `mask_token`, `absolute_pos_embed`, `relative_position_bias_table`)

```python
from autotimm import BackboneConfig, ImageClassifier

model = ImageClassifier(
    backbone=BackboneConfig(
        model_name="vit_base_patch16_224",
        pretrained=True,
        drop_path_rate=0.1,
    ),
    num_classes=100,
    optimizer="adamw",
    lr=5e-4,
    weight_decay=0.05,
    backbone_lr_mult=1.0,    # Can also combine with backbone_lr_mult < 1.0
    layer_decay=0.75,        # Each shallower transformer block gets 0.75x LR
    scheduler="cosine",
    warmup_epochs=5,
    warmup_start_factor=0.01,
    metrics="default",
)
```

---

### 5. Built-in LR Warmup (`warmup_epochs`, `warmup_start_factor`)

All five task models support built-in linear warmup via `warmup_epochs` and `warmup_start_factor` (default `0.01`, starting at 1% of peak LR and ramping linearly to 100%):

```python
model = ImageClassifier(
    backbone="vit_small_patch16_224",
    num_classes=10,
    lr=3e-4,
    scheduler="cosine",        # Also works with "step", "multistep", "exponential", "cosine_with_restarts"
    warmup_epochs=5,
    warmup_start_factor=0.01,
    metrics="default",
)
```

- For PyTorch schedulers (`cosine`, `step`, `multistep`, `exponential`), AutoTimm wraps the scheduler in `LinearLR` → `SequentialLR` and automatically adjusts `CosineAnnealingLR.T_max` so the cosine decay spans the post-warmup steps/epochs.
- For `cosine_with_restarts` (timm `CosineLRScheduler`), `warmup_epochs` and `warmup_start_factor` are forwarded to `warmup_t` and `warmup_lr_init` automatically.
- Schedulers with built-in warmup (`onecycle`, `yolox`) or metric-triggered reduction (`plateau`) keep their native behavior.

---

### 6. Single-Run Progressive Unfreezing (`GradualUnfreezeCallback`)

Instead of managing two separate `trainer.fit()` calls manually, use `GradualUnfreezeCallback` (exported from both `autotimm` and `autotimm.callbacks`) to run head warmup and progressive top-to-bottom unfreezing in **a single `trainer.fit()` call**:

```python
from autotimm import (
    AutoTrainer,
    BackboneConfig,
    GradualUnfreezeCallback,
    ImageClassifier,
    ImageDataModule,
    TransformConfig,
)

transform_cfg = TransformConfig(
    preset="randaugment",
    image_size=224,
    use_timm_config=True,
)
data = ImageDataModule(
    data_dir="./dataset",
    backbone="vit_base_patch16_224",
    transform_config=transform_cfg,
    batch_size=32,
)
data.setup("fit")

model = ImageClassifier(
    backbone=BackboneConfig(
        model_name="vit_base_patch16_224",
        pretrained=True,
        drop_path_rate=0.1,
    ),
    num_classes=data.num_classes,
    optimizer="adamw",
    lr=1e-3,
    weight_decay=0.05,
    scheduler="cosine",
    warmup_epochs=2,
    transform_config=transform_cfg,
    metrics="default",
    compile_model="auto",
)

unfreeze_cb = GradualUnfreezeCallback(
    unfreeze_epoch=5,           # Epochs 0..4 train only the task head
    unfreeze_all=False,         # Progressively unfreeze deepest blocks first
    blocks_per_step=2,          # Unfreeze 2 transformer blocks per step
    unfreeze_every_n_epochs=1,  # Unfreeze every epoch once started
    backbone_lr=None,           # Use current_head_lr * backbone_lr_mult
    backbone_lr_mult=0.1,       # Backbone blocks join at 0.1x head LR
    weight_decay=None,          # Inherit optimizer weight_decay (0.0 for biases/norms/tokens)
)

trainer = AutoTrainer(
    max_epochs=25,
    precision="bf16-mixed",
    gradient_clip_val=1.0,
    tuner_config=False,
    callbacks=[unfreeze_cb],
    checkpoint_monitor="val/accuracy",
    checkpoint_mode="max",
)

trainer.fit(model, datamodule=data)
trainer.test(model, datamodule=data)
```

#### How `GradualUnfreezeCallback` Works Under the Hood

1. **At fit start**: Discovers ordered backbone block/stage groups (supporting ViT/DeiT/EVA/DINOv2/BEiT `blocks`, Swin/ConvNeXt/PVT/MaxViT `layers`/`stages`, ResNet `layer1..4`, CSPDarknet `dark2..5`, and generic fallbacks) and freezes the entire backbone in `eval()` mode.
2. **At `unfreeze_epoch` and every `unfreeze_every_n_epochs`**: Unfreezes `blocks_per_step` blocks starting from the **deepest** block backward toward the stem/patch embeddings (or the entire backbone at once when `unfreeze_all=True`).
3. **Mode isolation**: Unfrozen blocks switch to `train()` mode while still-frozen blocks remain pinned in `eval()` mode—even after validation epochs finish.
4. **Seamless optimizer & scheduler sync**: Dynamically calls `optimizer.add_param_group(...)` (separating 2D+ weights from biases/1D norms/token embeddings so no-decay parameters always get `weight_decay=0.0`) and synchronizes active LR schedulers (`CosineAnnealingLR`, `StepLR`, `SequentialLR`, `ReduceLROnPlateau`, `LambdaLR`, timm schedulers, etc.) automatically.

#### `GradualUnfreezeCallback` Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `unfreeze_epoch` | `int` | `5` | 0-indexed epoch to begin unfreezing (`0 .. unfreeze_epoch - 1` train head only) |
| `unfreeze_all` | `bool` | `False` | If `True`, unfreeze the entire backbone at `unfreeze_epoch`; if `False`, unfreeze progressively |
| `blocks_per_step` | `int` | `2` | Number of backbone blocks/stages to unfreeze per step when `unfreeze_all=False` |
| `unfreeze_every_n_epochs` | `int` | `1` | Interval (in epochs) between unfreezing steps once `current_epoch >= unfreeze_epoch` |
| `backbone_lr` | `float \| None` | `None` | Explicit LR for newly unfrozen backbone groups (overrides `backbone_lr_mult` when set) |
| `backbone_lr_mult` | `float` | `0.1` | Multiplier applied to the active optimizer LR when `backbone_lr is None` |
| `weight_decay` | `float \| None` | `None` | Weight decay for newly unfrozen 2D+ weights (`None` inherits optimizer default; biases/norms/embeddings always use `0.0`) |

> [!NOTE]
> **`GradualUnfreezeCallback` vs. `layer_decay`:** Choose one strategy per run. Because `GradualUnfreezeCallback` freezes the entire backbone before `configure_optimizers()` runs and later adds unfrozen groups with uniform `backbone_lr` / `backbone_lr_mult`, combining it with `layer_decay` on the model emits a `UserWarning`. Similarly, passing `unfreeze_all=True` with non-default `blocks_per_step`/`unfreeze_every_n_epochs` or setting both `backbone_lr` and a non-default `backbone_lr_mult` emits a warning explaining which option takes precedence.

#### Using `GradualUnfreezeCallback` on Dense Tasks (Swin Detection / Segmentation)

```python
from autotimm import (
    AutoTrainer,
    DetectionDataModule,
    GradualUnfreezeCallback,
    ObjectDetector,
)

data = DetectionDataModule(
    data_dir="./coco",
    image_size=640,
    batch_size=8,
    backbone="swin_tiny_patch4_window7_224",
)

model = ObjectDetector(
    backbone="swin_tiny_patch4_window7_224",  # 4-stage out_indices auto-adapted to (1, 2, 3)
    num_classes=80,
    optimizer="adamw",
    lr=2e-4,
    weight_decay=0.05,
    scheduler="cosine",
    warmup_epochs=1,
    metrics="default",
)

trainer = AutoTrainer(
    max_epochs=24,
    precision="bf16-mixed",
    gradient_clip_val=1.0,
    tuner_config=False,
    callbacks=[
        GradualUnfreezeCallback(
            unfreeze_epoch=3,
            blocks_per_step=2,
            backbone_lr_mult=0.1,
        )
    ],
    checkpoint_monitor="val/map",
    checkpoint_mode="max",
)
trainer.fit(model, datamodule=data)
```

---

### Fine-Tuning Recipe Table by Dataset Size

| Scenario | Dataset Size | Recommended Strategy | Peak `lr` | `backbone_lr_mult` / `layer_decay` | `warmup_epochs` | `drop_path_rate` | Regularization & Trainer |
|----------|--------------|----------------------|-----------|------------------------------------|-----------------|------------------|--------------------------|
| **Small Classification** | `< 5k` images | `freeze_backbone=True` (linear probe) or `GradualUnfreezeCallback(unfreeze_epoch=5, blocks_per_step=2)` | `1e-3` (head) | `backbone_lr_mult=0.05`–`0.1` | `3–5` | `0.1`–`0.2` | `weight_decay=0.05`, `label_smoothing=0.1`, `gradient_clip_val=1.0`, `15–25` epochs |
| **Medium Classification** | `5k–50k` images | Single-run fine-tune with `layer_decay` OR `GradualUnfreezeCallback(unfreeze_epoch=3)` | `3e-4`–`5e-4` | `layer_decay=0.75` (`backbone_lr_mult=0.1`–`1.0`) | `3–5` | `0.1` | `weight_decay=0.05`, `mixup_alpha=0.2`, `label_smoothing=0.1`, `20–40` epochs |
| **Large Classification** | `> 50k` images | End-to-end fine-tuning with `layer_decay` | `1e-4`–`3e-4` | `layer_decay=0.80`–`0.85` | `5` | `0.1`–`0.2` | `weight_decay=0.05`, `mixup_alpha=0.2`–`0.4`, `precision="bf16-mixed"`, `30–50` epochs |
| **Dense Tasks (Swin Det / Seg)** | Any COCO / Cityscapes / custom | `swin_tiny/small/base` + `GradualUnfreezeCallback(unfreeze_epoch=2)` or `backbone_lr_mult=0.1` + `layer_decay=0.75` | `1e-4`–`2e-4` | `backbone_lr_mult=0.1`, `layer_decay=0.75` | `1–3` | `0.2` | `weight_decay=0.05`, `gradient_clip_val=1.0`, `precision="bf16-mixed"`, batch `4–8` |

!!! tip "Disable `AutoTrainer` LR Finder When Using `GradualUnfreezeCallback` or Custom Fine-Tuning Schedules"
    Pass `tuner_config=False` when you already know your fine-tuning learning rate or are using `GradualUnfreezeCallback` / `layer_decay`, so `AutoTrainer` preserves your carefully scaled per-layer learning rates.

---

## Part 2 — Training Vision Transformers From Scratch

Unlike CNNs, pure Vision Transformers (`vit_*`, `deit_*`) do not have built-in translation equivariance or locality inductive biases. When `pretrained=False`, a ViT must learn spatial relationships purely from data. Successful from-scratch training requires:

1. **Strong data augmentation** (`RandAugment` or Albumentations `"strong"`, plus `mixup_alpha=0.8`)
2. **Regularization** (`drop_path_rate=0.1`–`0.3`, `weight_decay=0.05`, `label_smoothing=0.1`)
3. **Long linear warmup + cosine decay** (`warmup_epochs=20`, `warmup_start_factor=0.001`, `max_epochs=300`)
4. **Numerical stability** (`precision="bf16-mixed"`, `gradient_clip_val=1.0`, `optimizer="adamw"`)
5. **Large effective batch size** (multi-GPU DDP and/or `accumulate_grad_batches`)

### Complete From-Scratch ViT Training Recipe

```python
from autotimm import (
    AutoTrainer,
    BackboneConfig,
    ImageClassifier,
    ImageDataModule,
    LoggerConfig,
    LoggingConfig,
    TransformConfig,
)


def main():
    # 1. Strong augmentation pipeline (supports image_backend="auto" | "pil" | "opencv")
    transform_cfg = TransformConfig(
        preset="randaugment",  # Or backend="albumentations", preset="strong"
        image_size=224,
        image_backend="auto",
    )

    data = ImageDataModule(
        data_dir="./imagenet_or_large_dataset",
        image_size=224,
        batch_size=128,         # Effective batch = 128 * 2 GPUs * accumulate = 512..1024
        num_workers=8,
        transform_config=transform_cfg,
        image_backend="auto",
    )
    data.setup("fit")

    # 2. From-scratch ViT backbone with stochastic depth
    #    Use drop_path_rate=0.1 (Small), 0.2 (Base), or 0.3 (Large)
    backbone_cfg = BackboneConfig(
        model_name="vit_small_patch16_224",
        pretrained=False,
        drop_rate=0.0,
        drop_path_rate=0.1,
    )

    # 3. Model with DeiT-style regularization and long warmup + cosine decay
    model = ImageClassifier(
        backbone=backbone_cfg,
        num_classes=data.num_classes,
        metrics="default",
        transform_config=transform_cfg,
        optimizer="adamw",
        lr=1e-3,
        weight_decay=0.05,
        scheduler="cosine",
        warmup_epochs=20,
        warmup_start_factor=0.001,
        mixup_alpha=0.8,
        label_smoothing=0.1,
        logging_config=LoggingConfig(
            log_learning_rate=True,
            log_gradient_norm=True,
        ),
        compile_model="auto",
    )

    # 4. Multi-GPU training with bf16 mixed precision and gradient clipping
    trainer = AutoTrainer(
        max_epochs=300,
        accelerator="gpu",
        devices=[0, 1],
        strategy="ddp",
        accumulate_grad_batches=2,  # Effective batch = 128 * 2 * 2 = 512
        precision="bf16-mixed",
        gradient_clip_val=1.0,
        tuner_config=False,
        logger=[LoggerConfig(backend="tensorboard", params={"save_dir": "logs"})],
        checkpoint_monitor="val/accuracy",
        checkpoint_mode="max",
    )

    trainer.fit(model, datamodule=data)
    trainer.test(model, datamodule=data)


if __name__ == "__main__":
    main()
```

### Scaling Hyperparameters by ViT Size (From Scratch)

| Model | `drop_path_rate` | Effective Batch Size | Peak `lr` (AdamW) | `weight_decay` | `warmup_epochs` | `max_epochs` |
|-------|------------------|----------------------|-------------------|----------------|-----------------|--------------|
| `vit_tiny_patch16_224` | `0.05`–`0.1` | `512`–`1024` | `1e-3` | `0.05` | `10–20` | `300` |
| `vit_small_patch16_224` | `0.1` | `512`–`1024` | `1e-3` | `0.05` | `20` | `300` |
| `vit_base_patch16_224` | `0.2` | `1024` | `1e-3` | `0.05` | `20–30` | `300` |
| `vit_large_patch16_224` | `0.3` | `1024`–`2048` | `5e-4`–`1e-3` | `0.05` | `30` | `300` |

*Linear LR scaling rule*: $\text{lr} \approx 5\times 10^{-4} \times \frac{\text{effective\_batch\_size}}{512}$.

---

### Practical Checklist & Troubleshooting

| Symptom | Likely Cause | Fix in AutoTimm |
|---------|--------------|-----------------|
| **NaN / exploding loss** | FP16 overflow in attention softmax or aggressive early updates | Switch from `"16-mixed"` to `precision="bf16-mixed"`, set `gradient_clip_val=1.0`, and increase `warmup_epochs` (e.g., `10–20`) with `warmup_start_factor=0.001`. |
| **Severe overfitting** | Too little regularization for model capacity | Increase `drop_path_rate` (`0.2`–`0.3`), enable `mixup_alpha=0.8` and `label_smoothing=0.1`, use `TransformConfig(preset="randaugment")` or Albumentations `"strong"`, and set `weight_decay=0.05`. |
| **Poor accuracy on small datasets (`< 100k` images) from scratch** | ViTs lack CNN inductive biases and need large datasets to learn spatial priors | Strongly prefer **pretrained fine-tuning** (`pretrained=True` with `GradualUnfreezeCallback` or `layer_decay=0.75`). If you must train from scratch on smaller data, prefer hierarchical hybrids (`swin_tiny_*`, `convnext_tiny`, `coatnet_*`). |
| **Validation accuracy drops right after unfreezing** | Backbone LR too high or BatchNorm/LayerNorm shock | Lower `backbone_lr_mult` (`0.05`–`0.1`), add `layer_decay=0.75`, enable `gradient_clip_val=1.0`, and use `GradualUnfreezeCallback(blocks_per_step=2)`. |
| **Mismatch between training and inference accuracy** | Wrong normalization stats (ImageNet vs `(0.5, 0.5, 0.5)`) | Share one `TransformConfig(use_timm_config=True)` between your DataModule and model. |

---

## See Also

- [Metrics, Optimizers & LR Schedulers](../training/optimizers-schedulers-metrics.md) — Complete reference for optimizers, schedulers, warmup, and custom components
- [Training Guide](../training/training.md) — `AutoTrainer`, mixed precision, multi-GPU DDP, and auto-tuning
- [ImageClassifier](../models/image-classifier.md) — Classification model configuration and `BackboneConfig`
- [ObjectDetector](../models/object-detector.md) — Using Swin and hierarchical transformers for detection
- [HuggingFace Transformers Integration](../integration/huggingface-transformers-integration.md) — Training Hugging Face `transformers` models with `AutoTrainer`
