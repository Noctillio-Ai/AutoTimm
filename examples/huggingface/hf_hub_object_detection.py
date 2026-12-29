"""Example: Object Detection with Hugging Face Hub Models.

Demonstrates using HF Hub backbones with ``ObjectDetector`` (both FCOS and YOLOX
detection architectures), analyzing FPN multi-scale feature channels, and
configuring training with ``metrics="default"`` and ``compile_model="auto"``.

Usage:
    python examples/huggingface/hf_hub_object_detection.py
"""

from __future__ import annotations

import autotimm as at
from autotimm import (
    AutoTrainer,
    DetectionDataModule,
    ObjectDetector,
    list_hf_hub_backbones,
)


def discover_detection_backbones():
    """Discover object detection backbones on HF Hub."""
    print("=" * 80)
    print("Discovering Object Detection Backbones on HF Hub")
    print("=" * 80)

    for family in ("resnet", "resnext", "efficientnet", "convnext"):
        models = list_hf_hub_backbones(model_name=family, limit=3)
        print(f"\n{family.upper()}:")
        for m in models:
            print(f"  - {m}")


def analyze_feature_pyramid_capabilities():
    """Analyze multi-scale feature extraction channels for FPN detection."""
    print("\n" + "=" * 80)
    print("Analyzing Multi-Scale Feature Pyramid Capabilities")
    print("=" * 80)

    models_to_analyze = [
        "hf-hub:timm/resnet50.a1_in1k",
        "timm/resnext50_32x4d.a1_in1k",
        "hf-hub:timm/convnext_tiny.fb_in22k",
        "timm/efficientnet_b3.ra2_in1k",
    ]

    print(f"\n{'Model':<42} {'Params':>12} {'Levels':>8} {'Last 4 Channels':<25}")
    print("-" * 92)

    for model_name in models_to_analyze:
        try:
            backbone = at.create_feature_backbone(model_name)
            params = at.count_parameters(backbone, trainable_only=False)
            channels = at.get_feature_channels(backbone)
            short_name = model_name.replace("hf-hub:timm/", "").replace("timm/", "")
            print(
                f"{short_name:<42} {params:>12,} {len(channels):>8} {str(channels[-4:]):<25}"
            )
        except Exception as exc:
            print(f"{model_name:<42} Error: {exc}")


def compare_detection_backbones():
    """Compare parameter counts across FCOS and YOLOX ObjectDetectors."""
    print("\n" + "=" * 80)
    print("Comparing ObjectDetector Configurations (FCOS & YOLOX)")
    print("=" * 80)

    configs = [
        ("MobileNetV3 (FCOS)", "hf-hub:timm/mobilenetv3_large_100.ra_in1k", "fcos"),
        ("ResNet50 (FCOS)", "hf-hub:timm/resnet50.a1_in1k", "fcos"),
        ("ResNet50 (YOLOX)", "timm/resnet50.a1_in1k", "yolox"),
        ("ConvNeXt-Tiny (FCOS)", "hf-hub:timm/convnext_tiny.fb_in22k", "fcos"),
    ]

    print(f"\n{'Configuration':<26} {'Parameters':>15}")
    print("-" * 44)
    for label, backbone_name, arch in configs:
        try:
            model = ObjectDetector(
                backbone=backbone_name,
                num_classes=80,
                detection_arch=arch,
                fpn_channels=256,
                compile_model="auto",
            )
            params = at.count_parameters(model, trainable_only=False)
            print(f"{label:<26} {params:>15,}")
        except Exception as exc:
            print(f"{label:<26} Error: {exc}")


def train_hf_detector(
    data_dir: str = "./coco",
    backbone: str = "hf-hub:timm/resnet50.a1_in1k",
    detection_arch: str = "fcos",
    image_size: int = 640,
    batch_size: int = 4,
):
    """Train an ObjectDetector on a COCO-format dataset using an HF Hub backbone."""
    data = DetectionDataModule(
        data_dir=data_dir,
        image_size=image_size,
        batch_size=batch_size,
        num_workers=4,
    )

    model = ObjectDetector(
        backbone=backbone,
        num_classes=80,
        detection_arch=detection_arch,
        fpn_channels=256,
        metrics="default",
        lr=1e-3,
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
        accumulate_grad_batches=4,
        logger=False,
        tuner_config=False,
    )
    trainer.fit(model, datamodule=data)
    trainer.test(model, datamodule=data)


def main():
    discover_detection_backbones()
    analyze_feature_pyramid_capabilities()
    compare_detection_backbones()

    # Uncomment with your COCO dataset path to train:
    # train_hf_detector(data_dir="./coco", backbone="hf-hub:timm/resnet50.a1_in1k")
    # train_hf_detector(
    #     data_dir="./coco",
    #     backbone="timm/convnext_tiny.fb_in22k",
    #     detection_arch="yolox",
    # )


if __name__ == "__main__":
    main()
