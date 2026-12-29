"""Example: Semantic Segmentation with Hugging Face Hub Models.

Demonstrates using HF Hub backbones with ``SemanticSegmentor`` (DeepLabV3+ and
FCN heads), ``loss_fn="combined"`` alias, ``metrics="default"``, and
``compile_model="auto"``.

Usage:
    python examples/huggingface/hf_hub_segmentation.py
"""

from __future__ import annotations

import autotimm as at
from autotimm import (
    AutoTrainer,
    SegmentationDataModule,
    SemanticSegmentor,
    list_hf_hub_backbones,
)


def discover_segmentation_backbones():
    """Discover suitable segmentation backbones on HF Hub."""
    print("=" * 80)
    print("Discovering Segmentation Backbones on HF Hub")
    print("=" * 80)

    for family in ("resnet", "convnext", "efficientnet", "mobilenet"):
        models = list_hf_hub_backbones(model_name=family, limit=3)
        print(f"\n{family.upper()}:")
        for m in models:
            print(f"  - {m}")


def compare_backbone_features():
    """Inspect multi-scale feature channels for segmentation backbones."""
    print("\n" + "=" * 80)
    print("Comparing Feature Extraction for Segmentation")
    print("=" * 80)

    models_to_compare = [
        "hf-hub:timm/resnet50.a1_in1k",
        "timm/convnext_tiny.fb_in22k",
        "hf-hub:timm/efficientnet_b2.ra_in1k",
        "timm/mobilenetv3_large_100.ra_in1k",
    ]

    print(f"\n{'Model':<45} {'Stages':>8} {'Channels':<30}")
    print("-" * 86)

    for model_name in models_to_compare:
        try:
            backbone = at.create_feature_backbone(model_name)
            channels = at.get_feature_channels(backbone)
            short_name = model_name.replace("hf-hub:timm/", "").replace("timm/", "")
            print(f"{short_name:<45} {len(channels):>8} {str(channels):<30}")
        except Exception as exc:
            print(f"{model_name:<45} Error: {exc}")


def train_hf_segmentor(
    data_dir: str = "./cityscapes",
    backbone: str = "hf-hub:timm/resnet50.a1_in1k",
    head_type: str = "deeplabv3plus",
    loss_fn: str = "combined",
    image_size: int = 512,
    batch_size: int = 4,
    lr: float = 1e-3,
):
    """Train a SemanticSegmentor on a Cityscapes-format dataset."""
    data = SegmentationDataModule(
        data_dir=data_dir,
        format="cityscapes",
        image_size=image_size,
        batch_size=batch_size,
        num_workers=4,
    )

    model = SemanticSegmentor(
        backbone=backbone,
        num_classes=19,
        head_type=head_type,
        loss_fn=loss_fn,  # Built-in alias: "combined" -> CombinedSegmentationLoss
        dice_weight=1.0,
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
        logger=False,
        tuner_config=False,
    )
    trainer.fit(model, datamodule=data)
    trainer.test(model, datamodule=data)


def main():
    discover_segmentation_backbones()
    compare_backbone_features()

    # Uncomment with your dataset path to run training:
    # train_hf_segmentor(
    #     data_dir="./cityscapes",
    #     backbone="hf-hub:timm/resnet50.a1_in1k",
    #     head_type="deeplabv3plus",
    #     loss_fn="combined",
    # )
    # train_hf_segmentor(
    #     data_dir="./cityscapes",
    #     backbone="timm/mobilenetv3_large_100.ra_in1k",
    #     head_type="fcn",
    #     loss_fn="combined",
    #     image_size=256,
    #     batch_size=8,
    # )


if __name__ == "__main__":
    main()
