"""Example: Image Classification with Hugging Face Hub Models.

Demonstrates discovering, comparing, and training CNN, Vision Transformer, and
edge-efficient backbones from Hugging Face Hub with AutoTimm.

Usage:
    python examples/huggingface/hf_hub_classification.py
"""

from __future__ import annotations

import autotimm as at
from autotimm import (
    AutoTrainer,
    ImageClassifier,
    ImageDataModule,
    list_hf_hub_backbones,
)


def discover_classification_backbones():
    """Discover classification backbones across architecture families on HF Hub."""
    print("=" * 80)
    print("Discovering Classification Backbones on HF Hub")
    print("=" * 80)

    for family in ("resnet", "vit", "efficientnet", "convnext", "mobilenet"):
        models = list_hf_hub_backbones(model_name=family, limit=3)
        print(f"\n{family.upper()}:")
        for m in models:
            print(f"  - {m}")


def compare_model_sizes():
    """Compare parameter counts and feature dimensions across HF Hub models."""
    print("\n" + "=" * 80)
    print("Comparing HF Hub Model Sizes")
    print("=" * 80)

    # Both 'hf-hub:timm/...' and shorthand 'timm/...' are supported
    models_to_compare = [
        "hf-hub:timm/mobilenetv3_small_100.lamb_in1k",
        "timm/resnet18.a1_in1k",
        "hf-hub:timm/resnet50.a1_in1k",
        "hf-hub:timm/vit_small_patch16_224.augreg_in21k_ft_in1k",
        "timm/convnext_tiny.fb_in22k",
    ]

    print(f"\n{'Model':<55} {'Parameters':>15} {'Features':>10}")
    print("-" * 80)

    for model_name in models_to_compare:
        try:
            backbone = at.create_backbone(model_name)
            params = at.count_parameters(backbone, trainable_only=False)
            short_name = model_name.replace("hf-hub:timm/", "").replace("timm/", "")
            print(f"{short_name:<55} {params:>15,} {backbone.num_features:>10}")
        except Exception as exc:
            print(f"{model_name:<55} Error: {exc}")


def train_hf_classifier(
    backbone: str = "hf-hub:timm/resnet50.a1_in1k",
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 64,
    max_epochs: int = 5,
    gradient_clip_val: float | None = None,
):
    """Train a CIFAR-10 classifier with any HF Hub backbone."""
    print("\n" + "=" * 80)
    print(f"Training ImageClassifier with {backbone}")
    print("=" * 80)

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
        metrics="default",
        lr=lr,
        optimizer="adamw",
        weight_decay=weight_decay,
        compile_model="auto",
    )
    print(model.summary()["formatted"])

    trainer = AutoTrainer(
        max_epochs=max_epochs,
        accelerator="auto",
        precision="16-mixed",
        gradient_clip_val=gradient_clip_val,
        logger=False,
        tuner_config=False,
    )
    trainer.fit(model, datamodule=data)
    trainer.test(model, datamodule=data)


def main():
    discover_classification_backbones()
    compare_model_sizes()

    # Uncomment one of these presets to run training:
    # train_hf_classifier("hf-hub:timm/resnet50.a1_in1k", lr=1e-3)
    # train_hf_classifier(
    #     "hf-hub:timm/vit_small_patch16_224.augreg_in21k_ft_in1k",
    #     lr=1e-4,
    #     weight_decay=0.05,
    #     batch_size=32,
    #     gradient_clip_val=1.0,
    # )
    # train_hf_classifier("timm/mobilenetv3_small_100.lamb_in1k", lr=1e-3, batch_size=128)


if __name__ == "__main__":
    main()
