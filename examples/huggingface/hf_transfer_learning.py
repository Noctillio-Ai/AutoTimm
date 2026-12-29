"""Example: Advanced Transfer Learning with HuggingFace Hub Models.

Demonstrates transfer learning strategies with HF Hub backbones:
- Two-phase fine-tuning (``freeze_backbone=True`` -> ``model.unfreeze_backbone()``)
- Progressive layer unfreezing (chain-thaw)
- Layer-wise learning rate decay (LLRD) parameter groups
- Choosing between ImageNet-1k and ImageNet-21k/22k pretrained backbones

Usage:
    python examples/huggingface/hf_transfer_learning.py
"""

from __future__ import annotations

import torch
from torch import nn

from autotimm import (
    AutoTrainer,
    ImageClassifier,
    ImageDataModule,
)


def count_trainable(model: nn.Module) -> int:
    """Return the number of trainable parameters in *model*."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def example_1_two_phase_transfer_learning():
    """Example 1: Two-phase transfer learning (freeze backbone -> unfreeze)."""
    print("=" * 80)
    print("Example 1: Two-Phase Transfer Learning (Freeze -> Unfreeze)")
    print("=" * 80)

    # Both "hf-hub:timm/..." and shorthand "timm/..." are accepted
    model = ImageClassifier(
        backbone="hf-hub:timm/resnet18.a1_in1k",
        num_classes=10,
        metrics="default",
        freeze_backbone=True,
        lr=1e-3,
        compile_model="auto",
    )

    total = sum(p.numel() for p in model.parameters())
    print(f"Phase 1 (frozen):   trainable={count_trainable(model):,} / {total:,}")

    # Phase 2: unfreeze backbone for full fine-tuning
    model.unfreeze_backbone()
    print(f"Phase 2 (unfrozen): trainable={count_trainable(model):,} / {total:,}")

    # Example AutoTrainer wiring (uncomment to run on CIFAR-10):
    _ = (ImageDataModule, AutoTrainer)
    print(
        """
# Full two-phase training loop:
data = ImageDataModule(data_dir="./data", dataset_name="CIFAR10", image_size=224, batch_size=64)
AutoTrainer(max_epochs=5, tuner_config=False).fit(model, datamodule=data)

model.unfreeze_backbone()
AutoTrainer(max_epochs=10, tuner_config=False).fit(model, datamodule=data)
"""
    )


def example_2_progressive_unfreezing():
    """Example 2: Progressive layer unfreezing (top stages to stem)."""
    print("=" * 80)
    print("Example 2: Progressive Unfreezing")
    print("=" * 80)

    model = ImageClassifier(
        backbone="timm/resnet50.a1_in1k",
        num_classes=10,
        metrics="default",
        freeze_backbone=True,
        compile_model="auto",
    )

    def unfreeze_matching(module: nn.Module, patterns: list[str]) -> None:
        for name, param in module.named_parameters():
            if any(pat in name for pat in patterns):
                param.requires_grad = True

    stages = [
        ("Stage 1: Head only", []),
        ("Stage 2: + layer4", ["backbone.layer4"]),
        ("Stage 3: + layer3", ["backbone.layer3"]),
        ("Stage 4: + layer2", ["backbone.layer2"]),
    ]

    for label, patterns in stages:
        if patterns:
            unfreeze_matching(model, patterns)
        print(f"  {label:<22s} -> trainable params: {count_trainable(model):,}")

    model.unfreeze_backbone()
    print(
        f"  {'Stage 5: All layers':<22s} -> trainable params: {count_trainable(model):,}"
    )


def get_layer_wise_lr_groups(
    model: nn.Module,
    base_lr: float = 1e-3,
    decay_factor: float = 0.8,
) -> list[dict]:
    """Create optimizer parameter groups with layer-wise learning rate decay (LLRD)."""
    layer_groups = [
        (["head"], "head", 1.0),
        (["backbone.layer4"], "layer4", decay_factor),
        (["backbone.layer3"], "layer3", decay_factor**2),
        (["backbone.layer2"], "layer2", decay_factor**3),
        (["backbone.layer1"], "layer1", decay_factor**4),
        (["backbone.conv1", "backbone.bn1"], "stem", decay_factor**5),
    ]

    param_groups: list[dict] = []
    assigned: set[int] = set()

    print(
        f"\n{'Layer Group':<14} {'LR Mult':>10} {'Effective LR':>14} {'# Params':>12}"
    )
    print("-" * 54)

    for patterns, group_name, mult in layer_groups:
        params = []
        for name, param in model.named_parameters():
            if any(p in name for p in patterns) and id(param) not in assigned:
                params.append(param)
                assigned.add(id(param))
        if params:
            eff_lr = base_lr * mult
            param_groups.append({"params": params, "lr": eff_lr})
            print(
                f"{group_name:<14} {mult:>10.4f} {eff_lr:>14.6f} "
                f"{sum(p.numel() for p in params):>12,}"
            )

    remaining = [p for p in model.parameters() if id(p) not in assigned]
    if remaining:
        eff_lr = base_lr * decay_factor**6
        param_groups.append({"params": remaining, "lr": eff_lr})
        print(
            f"{'other':<14} {decay_factor**6:>10.4f} {eff_lr:>14.6f} "
            f"{sum(p.numel() for p in remaining):>12,}"
        )

    return param_groups


def example_3_layer_wise_lr_decay():
    """Example 3: Layer-wise learning rate decay (LLRD) optimizer setup."""
    print("\n" + "=" * 80)
    print("Example 3: Layer-wise Learning Rate Decay (LLRD)")
    print("=" * 80)

    model = ImageClassifier(
        backbone="hf-hub:timm/resnet50.a1_in1k",
        num_classes=10,
        freeze_backbone=False,
        compile_model="auto",
    )

    param_groups = get_layer_wise_lr_groups(model, base_lr=1e-3, decay_factor=0.8)
    optimizer = torch.optim.AdamW(param_groups, weight_decay=0.01)
    print(f"\nCreated {type(optimizer).__name__} with {len(param_groups)} LR groups.")


def example_4_pretraining_selection_guide():
    """Example 4: Selecting HF Hub pretraining datasets for transfer learning."""
    print("\n" + "=" * 80)
    print("Example 4: Pretraining Dataset Guide")
    print("=" * 80)

    recommendations = [
        ("Small dataset (<10k)", "freeze_backbone=True + head fine-tuning or LLRD"),
        ("Medium dataset (10k-100k)", "LLRD or progressive unfreezing on IN21k/IN22k"),
        ("Large dataset (>100k)", "Full fine-tuning on IN22k ConvNeXt or ViT"),
        ("Domain shift (medical/sat)", "IN21k/22k or semi-supervised backbones + LLRD"),
    ]
    for scenario, advice in recommendations:
        print(f"  {scenario:<28s} -> {advice}")


def main():
    example_1_two_phase_transfer_learning()
    example_2_progressive_unfreezing()
    example_3_layer_wise_lr_decay()
    example_4_pretraining_selection_guide()


if __name__ == "__main__":
    main()
