"""Example: Instance Segmentation with Hugging Face Hub Models.

Demonstrates using HF Hub backbones with ``InstanceSegmentor``, comparing
multi-scale FPN backbones, and configuring training with ``metrics="default"``
and ``compile_model="auto"``.

Usage:
    python examples/huggingface/hf_hub_instance_segmentation.py
"""

from __future__ import annotations

import autotimm as at
from autotimm import (
    AutoTrainer,
    InstanceSegmentationDataModule,
    InstanceSegmentor,
    list_hf_hub_backbones,
)


def discover_instance_segmentation_backbones():
    """Discover suitable instance segmentation backbones on HF Hub."""
    print("=" * 80)
    print("Discovering Instance Segmentation Backbones on HF Hub")
    print("=" * 80)

    for family in ("resnet", "resnext", "convnext"):
        models = list_hf_hub_backbones(model_name=family, limit=3)
        print(f"\n{family.upper()}:")
        for m in models:
            print(f"  - {m}")


def analyze_mask_head_compatibility():
    """Inspect FPN channel widths and parameter budgets across HF Hub backbones."""
    print("\n" + "=" * 80)
    print("Analyzing Backbone Features for Mask Head")
    print("=" * 80)

    backbones = [
        "hf-hub:timm/resnet50.a1_in1k",
        "timm/resnet101.a1_in1k",
        "hf-hub:timm/resnext50_32x4d.a1_in1k",
        "timm/convnext_tiny.fb_in22k",
    ]

    print(f"\n{'Backbone':<40} {'Params':>12} {'FPN Channels':<28}")
    print("-" * 82)

    for backbone_name in backbones:
        try:
            feature_backbone = at.create_feature_backbone(backbone_name)
            params = at.count_parameters(feature_backbone, trainable_only=False)
            channels = at.get_feature_channels(feature_backbone)
            short_name = backbone_name.replace("hf-hub:timm/", "").replace("timm/", "")
            print(f"{short_name:<40} {params:>12,} {str(channels[-4:]):<28}")
        except Exception as exc:
            print(f"{backbone_name:<40} Error: {exc}")


def compare_instance_segmentors():
    """Compare total parameter counts for InstanceSegmentor with HF Hub backbones."""
    print("\n" + "=" * 80)
    print("Comparing InstanceSegmentor Sizes")
    print("=" * 80)

    backbones = [
        ("ResNet18", "hf-hub:timm/resnet18.a1_in1k"),
        ("ResNet50", "hf-hub:timm/resnet50.a1_in1k"),
        ("ConvNeXt-Tiny", "timm/convnext_tiny.fb_in22k"),
    ]

    print(f"\n{'Backbone':<20} {'Parameters':>15}")
    print("-" * 38)
    for name, backbone_name in backbones:
        try:
            model = InstanceSegmentor(
                backbone=backbone_name,
                num_classes=80,
                fpn_channels=256,
                compile_model="auto",
            )
            params = at.count_parameters(model, trainable_only=False)
            print(f"{name:<20} {params:>15,}")
        except Exception as exc:
            print(f"{name:<20} Error: {exc}")


def train_hf_instance_segmentor(
    data_dir: str = "./coco",
    backbone: str = "hf-hub:timm/resnet50.a1_in1k",
    image_size: int = 640,
    batch_size: int = 2,
    lr: float = 1e-3,
):
    """Train an InstanceSegmentor on a COCO-format dataset."""
    data = InstanceSegmentationDataModule(
        data_dir=data_dir,
        image_size=image_size,
        batch_size=batch_size,
        num_workers=4,
    )

    model = InstanceSegmentor(
        backbone=backbone,
        num_classes=80,
        fpn_channels=256,
        mask_loss_weight=1.0,
        metrics="default",
        lr=lr,
        optimizer="adamw",
        weight_decay=1e-4,
        compile_model="auto",
    )
    print(model.summary(input_size=image_size)["formatted"])

    trainer = AutoTrainer(
        max_epochs=100,
        accelerator="auto",
        precision="16-mixed",
        gradient_clip_val=1.0,
        accumulate_grad_batches=8,
        logger=False,
        tuner_config=False,
    )
    trainer.fit(model, datamodule=data)
    trainer.test(model, datamodule=data)


def main():
    discover_instance_segmentation_backbones()
    analyze_mask_head_compatibility()
    compare_instance_segmentors()

    # Uncomment with your COCO instance segmentation dataset path to train:
    # train_hf_instance_segmentor(
    #     data_dir="./coco",
    #     backbone="hf-hub:timm/resnet50.a1_in1k",
    # )


if __name__ == "__main__":
    main()
