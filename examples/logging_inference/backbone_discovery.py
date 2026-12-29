"""Explore available backbones, YOLOX models, optimizers, schedulers, and transform presets.

This example demonstrates:
- Listing timm backbones with ``list_backbones()`` and source tagging (``with_source=True``)
- Discovering Hugging Face Hub models with ``list_hf_hub_backbones()`` and ``get_model_source()``
- Listing native YOLOX models with ``list_yolox_models()``
- Inspecting backbone properties and ``BackboneConfig`` options
- Discovering available optimizers, LR schedulers, and transform presets

Usage:
    python examples/logging_inference/backbone_discovery.py
"""

from __future__ import annotations

import autotimm as at
from autotimm import (
    BackboneConfig,
    get_model_source,
    list_hf_hub_backbones,
    list_optimizers,
    list_schedulers,
    list_transform_presets,
    list_yolox_models,
)


def main():
    print("=" * 70)
    print("AutoTimm Backbone & Component Discovery")
    print("=" * 70)

    # 1. Architecture families in timm
    all_models = at.list_backbones()
    print(f"\nTotal available timm backbones: {len(all_models)}")

    families = {
        "ResNet": "resnet*",
        "EfficientNet": "efficientnet*",
        "Vision Transformer": "vit_*",
        "ConvNeXt": "convnext*",
        "MobileNet": "*mobilenet*",
        "Swin Transformer": "swin_*",
        "MaxViT": "maxvit*",
    }
    print("\nArchitecture Families:")
    for name, pattern in families.items():
        total = len(at.list_backbones(pattern))
        pretrained = len(at.list_backbones(pattern, pretrained_only=True))
        print(f"  {name:.<28} {total:>5} total, {pretrained:>5} pretrained")

    # 2. Source detection (timm vs Hugging Face Hub, including timm/ shorthand)
    print("\nModel Source Detection:")
    for model_id in (
        "resnet50",
        "hf-hub:timm/resnet50.a1_in1k",
        "timm/convnext_tiny.fb_in22k",
    ):
        print(f"  {model_id:<35} -> {get_model_source(model_id).value}")

    # Optional: query HF Hub (requires network access and huggingface_hub)
    try:
        hf_sample = list_hf_hub_backbones(
            model_name="convnext", limit=3, with_source=True
        )
        print("\nSample HF Hub ConvNeXt models:")
        for name, source in hf_sample:
            print(f"  - {name} [{source.value}]")
    except Exception as exc:
        print(f"\nSkipped HF Hub lookup ({exc})")

    # 3. Native YOLOX detection models
    print("\nBuilt-in YOLOX Models:")
    for yolox_name in list_yolox_models():
        print(f"  - {yolox_name}")

    # 4. Inspect backbone parameter counts and feature dimensions (no weight download)
    print(
        "\nBackbone Architecture Comparison (pretrained=False for fast local inspection):"
    )
    print(f"  {'Model':<32} {'Params (M)':>12} {'Features':>10}")
    print("  " + "-" * 56)
    for model_name in (
        "resnet18",
        "resnet50",
        "efficientnet_b0",
        "mobilenetv3_small_100",
        "convnext_tiny",
        "vit_tiny_patch16_224",
    ):
        backbone = at.create_backbone(
            BackboneConfig(model_name=model_name, pretrained=False)
        )
        params = at.count_parameters(backbone, trainable_only=False)
        print(f"  {model_name:<32} {params / 1e6:>12.2f} {backbone.num_features:>10}")

    # 5. BackboneConfig regularization options
    cfg = BackboneConfig(
        model_name="vit_tiny_patch16_224",
        pretrained=False,
        drop_rate=0.1,
        drop_path_rate=0.1,
    )
    vit_backbone = at.create_backbone(cfg)
    print(
        f"\nBackboneConfig example: {cfg.model_name} "
        f"(features={vit_backbone.num_features}, drop_path_rate={cfg.drop_path_rate})"
    )

    # 6. Optimizers, schedulers, and transform presets
    optimizers = list_optimizers()
    schedulers = list_schedulers()
    print(
        f"\nOptimizers available: {len(optimizers['torch'])} torch, "
        f"{len(optimizers.get('timm', []))} timm"
    )
    print(
        f"Schedulers available: {len(schedulers['torch'])} torch, "
        f"{len(schedulers.get('timm', []))} timm"
    )

    print("\nTransform Presets (torchvision):")
    for name, desc in list_transform_presets(backend="torchvision", verbose=True):
        print(f"  {name:.<20} {desc}")

    print("\nTransform Presets (albumentations):")
    for name, desc in list_transform_presets(backend="albumentations", verbose=True):
        print(f"  {name:.<20} {desc}")


if __name__ == "__main__":
    main()
