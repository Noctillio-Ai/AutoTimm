---
description: Runnable AutoTimm examples for transfer learning, progressive unfreezing, and layer-wise LR decay with HuggingFace Hub vision backbones.
---

# Advanced Transfer Learning with HuggingFace Hub Models

**Script:** [`examples/huggingface/hf_transfer_learning.py`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/huggingface/hf_transfer_learning.py)

Apply two-phase fine-tuning, progressive unfreezing, and layer-wise learning rate decay (LLRD) with HuggingFace Hub backbones (`"hf-hub:timm/..."` or shorthand `"timm/..."`).

## Transfer Learning Strategies

```mermaid
graph TD
    A[Pretrained HF Hub Backbone] --> B{Strategy}
    B -->|Two-Phase| C1["freeze_backbone=True → unfreeze_backbone()"]
    B -->|Progressive| C2["Head → layer4 → layer3 → All"]
    B -->|LLRD| C3["Layer i LR = base_lr × decay^i"]
    C1 --> F[AutoTrainer.fit]
    C2 --> F
    C3 --> F

    style A fill:#2196F3,stroke:#1976D2
    style B fill:#1976D2,stroke:#1565C0
    style F fill:#2196F3,stroke:#1976D2
```

## Two-Phase Transfer Learning

Train the classification head first with `freeze_backbone=True`, then unfreeze the backbone via `model.unfreeze_backbone()`:

```python
from autotimm import AutoTrainer, ImageClassifier, ImageDataModule

data = ImageDataModule(
    data_dir="./data",
    dataset_name="CIFAR10",
    image_size=224,
    batch_size=64,
)

# Phase 1: Train head with frozen backbone
model = ImageClassifier(
    backbone="hf-hub:timm/resnet18.a1_in1k",
    num_classes=10,
    metrics="default",
    freeze_backbone=True,
    lr=1e-3,
    compile_model="auto",
)
AutoTrainer(max_epochs=5, logger=False, tuner_config=False).fit(model, datamodule=data)

# Phase 2: Unfreeze backbone and fine-tune end-to-end
model.unfreeze_backbone()
model._lr = 1e-4
AutoTrainer(max_epochs=10, logger=False, tuner_config=False).fit(model, datamodule=data)
```

---

## Progressive Unfreezing

Gradually unfreeze deeper stages from the head down toward the stem:

```python
from autotimm import AutoTrainer, ImageClassifier

# Shorthand "timm/..." normalizes automatically to "hf-hub:timm/..."
model = ImageClassifier(
    backbone="timm/resnet50.a1_in1k",
    num_classes=10,
    metrics="default",
    freeze_backbone=True,
    compile_model="auto",
)

def unfreeze_matching(module, patterns):
    for name, param in module.named_parameters():
        if any(pat in name for pat in patterns):
            param.requires_grad = True

# Stage 1: head only -> Stage 2: +layer4 -> Stage 3: +layer3 -> Stage 4: all
AutoTrainer(max_epochs=5, tuner_config=False).fit(model, datamodule=data)

unfreeze_matching(model, ["backbone.layer4"])
AutoTrainer(max_epochs=3, tuner_config=False).fit(model, datamodule=data)

unfreeze_matching(model, ["backbone.layer3"])
AutoTrainer(max_epochs=3, tuner_config=False).fit(model, datamodule=data)

model.unfreeze_backbone()
AutoTrainer(max_epochs=5, tuner_config=False).fit(model, datamodule=data)
```

---

## Layer-Wise Learning Rate Decay (LLRD)

Assign larger learning rates to the task head and exponentially decaying learning rates to earlier backbone stages:

```python
import torch
from autotimm import ImageClassifier


def get_layer_wise_lr_groups(model, base_lr=1e-3, decay_factor=0.8):
    layer_groups = [
        (["head"], 1.0),
        (["backbone.layer4"], decay_factor),
        (["backbone.layer3"], decay_factor**2),
        (["backbone.layer2"], decay_factor**3),
        (["backbone.layer1"], decay_factor**4),
        (["backbone.conv1", "backbone.bn1"], decay_factor**5),
    ]

    param_groups, assigned = [], set()
    for patterns, mult in layer_groups:
        params = [
            p for n, p in model.named_parameters()
            if any(pat in n for pat in patterns) and id(p) not in assigned
        ]
        if params:
            assigned.update(id(p) for p in params)
            param_groups.append({"params": params, "lr": base_lr * mult})

    remaining = [p for p in model.parameters() if id(p) not in assigned]
    if remaining:
        param_groups.append({"params": remaining, "lr": base_lr * decay_factor**6})
    return param_groups


model = ImageClassifier(
    backbone="hf-hub:timm/resnet50.a1_in1k",
    num_classes=10,
    compile_model="auto",
)
optimizer = torch.optim.AdamW(get_layer_wise_lr_groups(model, base_lr=1e-3, decay_factor=0.8), weight_decay=0.01)
```

---

## Pretraining & Strategy Selection Guide

| Scenario | Recommended Strategy |
|----------|----------------------|
| **Small dataset (<10k)** | `freeze_backbone=True` + head fine-tuning or LLRD |
| **Medium dataset (10k–100k)** | LLRD or progressive unfreezing on ImageNet-21k/22k backbones |
| **Large dataset (>100k)** | Full fine-tuning on IN22k ConvNeXt or ViT |
| **Large domain shift (medical, satellite)** | IN21k/22k or semi-supervised backbones + progressive unfreezing / LLRD |

## Run the Example

```bash
python examples/huggingface/hf_transfer_learning.py
```

## Related Examples

- [HuggingFace Hub Models](huggingface-hub.md)
- [Hyperparameter Tuning](../utilities/hf_hyperparameter_tuning.md)
- [Custom Data](../utilities/hf_custom_data.md)
