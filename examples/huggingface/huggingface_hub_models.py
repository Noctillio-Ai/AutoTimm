"""Example: Using Hugging Face Hub models with AutoTimm.

This example demonstrates:
- Discovering HF Hub models with ``list_hf_hub_backbones()``
- Using both ``"hf-hub:timm/..."`` and shorthand ``"timm/..."`` names (normalized automatically)
- Checking model origin via ``get_model_source()``
- Training an ``ImageClassifier`` with ``metrics="default"`` and ``compile_model="auto"``

Usage:
    python examples/huggingface/huggingface_hub_models.py
"""

from __future__ import annotations

import autotimm as at
from autotimm import (
    AutoTrainer,
    ImageClassifier,
    ImageDataModule,
    get_model_source,
    list_hf_hub_backbones,
)


def discover_hf_hub_models():
    """Discover available timm-compatible models on Hugging Face Hub."""
    print("=" * 80)
    print("Discovering Hugging Face Hub Models")
    print("=" * 80)

    print("\nOfficial timm models on HF Hub (first 10):")
    for model_name, source in list_hf_hub_backbones(limit=10, with_source=True):
        print(f"  - {model_name} [{source.value}]")

    print("\nSearching for ResNet models on HF Hub:")
    for model_name in list_hf_hub_backbones(model_name="resnet", limit=5):
        print(f"  - {model_name}")

    print("\nSearching for ConvNeXt models on HF Hub:")
    for model_name in list_hf_hub_backbones(model_name="convnext", limit=5):
        print(f"  - {model_name}")


def demonstrate_name_normalization():
    """Show automatic normalization of 'hf-hub:...' and shorthand 'timm/...' names."""
    print("\n" + "=" * 80)
    print("Name Normalization & Source Detection")
    print("=" * 80)

    # Both 'hf-hub:timm/...' and shorthand 'timm/...' resolve to HF Hub
    for model_id in (
        "resnet18",
        "hf-hub:timm/resnet18.a1_in1k",
        "timm/resnet18.a1_in1k",
    ):
        print(f"  {model_id:<35} -> source={get_model_source(model_id).value}")

    timm_backbone = at.create_backbone("resnet18")
    hf_backbone = at.create_backbone("timm/resnet18.a1_in1k")
    print(
        f"\ntimm resnet18 features={timm_backbone.num_features}, "
        f"params={at.count_parameters(timm_backbone, trainable_only=False):,}"
    )
    print(
        f"HF   resnet18 features={hf_backbone.num_features}, "
        f"params={at.count_parameters(hf_backbone, trainable_only=False):,}"
    )


def train_with_hf_hub_model():
    """Train an image classifier using a Hugging Face Hub backbone."""
    print("\n" + "=" * 80)
    print("Training with Hugging Face Hub Model")
    print("=" * 80)

    data = ImageDataModule(
        data_dir="./data",
        dataset_name="CIFAR10",
        image_size=224,
        batch_size=32,
        num_workers=4,
    )

    # Both "hf-hub:timm/resnet50.a1_in1k" and shorthand "timm/resnet50.a1_in1k" work
    model = ImageClassifier(
        backbone="hf-hub:timm/resnet50.a1_in1k",
        num_classes=10,
        metrics="default",
        lr=1e-3,
        optimizer="adamw",
        compile_model="auto",
    )
    print(model.summary()["formatted"])

    trainer = AutoTrainer(
        max_epochs=5,
        accelerator="auto",
        precision="16-mixed",
        logger=False,
        tuner_config=False,
    )
    trainer.fit(model, datamodule=data)
    trainer.test(model, datamodule=data)


def main():
    """Run all HF Hub introduction examples."""
    discover_hf_hub_models()
    demonstrate_name_normalization()

    # Uncomment to run full CIFAR-10 training:
    # train_with_hf_hub_model()


if __name__ == "__main__":
    main()
