"""Explore available YOLOX models, backbones, necks, and heads.

This script demonstrates how to discover and inspect official YOLOX variants
and components available in AutoTimm, including official pretrained weight
availability for ``YOLOXDetector``.

Usage:
    python examples/computer_vision/explore_yolox_models.py
"""

from autotimm import (
    get_yolox_model_info,
    list_yolox_backbones,
    list_yolox_heads,
    list_yolox_models,
    list_yolox_necks,
)

PRETRAINED_AVAILABLE = {"yolox-tiny", "yolox-s", "yolox-m", "yolox-l", "yolox-x"}


def main():
    print("\n" + "=" * 80)
    print("YOLOX Models Explorer")
    print("=" * 80 + "\n")

    # 1. List all models
    print("Available YOLOX Models:")
    print("-" * 80)
    models = list_yolox_models()
    for model in models:
        info = get_yolox_model_info(model)
        pretrained_tag = "yes" if model in PRETRAINED_AVAILABLE else "no (scratch)"
        print(
            f"  {model:<12} - Params: {info['params']:<8} "
            f"FLOPs: {info['flops']:<8} mAP: {info['mAP']:<6.1f} "
            f"Pretrained: {pretrained_tag:<13} ({info['description']})"
        )
    print()

    # 2. Show detailed model info for YOLOX-S
    print("\nDetailed Info for YOLOX-S:")
    print("-" * 80)
    info = get_yolox_model_info("yolox-s")
    print("  Model Name:        yolox-s")
    print(f"  Depth Multiplier:  {info['depth']}")
    print(f"  Width Multiplier:  {info['width']}")
    print(f"  Backbone:          {info['backbone']}")
    print(f"  Neck:              {info['neck']}")
    print(f"  Head:              {info['head']}")
    print(f"  Backbone Channels: {info['backbone_channels']}")
    print(f"  Neck Channels:     {info['neck_channels']}")
    print(f"  Parameters:        {info['params']}")
    print(f"  FLOPs:             {info['flops']}")
    print(f"  mAP (COCO):        {info['mAP']}")
    print(f"  Input Size:        {info['input_size']}x{info['input_size']}")
    print(f"  Description:       {info['description']}")
    print()

    # 3. List components
    print("\nAvailable Backbones:")
    print("-" * 80)
    for backbone in list_yolox_backbones():
        print(f"  - {backbone}")

    print("\nAvailable Necks:")
    print("-" * 80)
    for neck in list_yolox_necks():
        print(f"  - {neck}")

    print("\nAvailable Heads:")
    print("-" * 80)
    for head in list_yolox_heads():
        print(f"  - {head}")
    print()

    # 4. Verbose output for all components
    print("\n" + "=" * 80)
    print("Verbose Mode - Full Details")
    print("=" * 80 + "\n")

    list_yolox_models(verbose=True)
    list_yolox_backbones(verbose=True)
    list_yolox_necks(verbose=True)
    list_yolox_heads(verbose=True)

    # 5. Nano vs X comparison
    print("\n" + "=" * 80)
    print("Comparison: Nano vs X")
    print("=" * 80 + "\n")

    nano_info = get_yolox_model_info("yolox-nano")
    x_info = get_yolox_model_info("yolox-x")

    print(f"{'Metric':<20} {'YOLOX-Nano':<15} {'YOLOX-X':<15} {'Ratio'}")
    print("-" * 80)
    print(
        f"{'Parameters':<20} {nano_info['params']:<15} "
        f"{x_info['params']:<15} {99.1 / 0.9:.1f}x"
    )
    print(
        f"{'FLOPs':<20} {nano_info['flops']:<15} "
        f"{x_info['flops']:<15} {281.9 / 1.1:.1f}x"
    )
    print(
        f"{'mAP (COCO)':<20} {nano_info['mAP']:<15} "
        f"{x_info['mAP']:<15} {x_info['mAP'] / nano_info['mAP']:.2f}x"
    )
    print(
        f"{'Input Size':<20} {nano_info['input_size']:<15} "
        f"{x_info['input_size']:<15} {x_info['input_size'] / nano_info['input_size']:.2f}x"
    )
    print(
        f"{'Depth Multiplier':<20} {nano_info['depth']:<15} "
        f"{x_info['depth']:<15} {x_info['depth'] / nano_info['depth']:.2f}x"
    )
    print(
        f"{'Width Multiplier':<20} {nano_info['width']:<15} "
        f"{x_info['width']:<15} {x_info['width'] / nano_info['width']:.2f}x"
    )
    print()

    print("Quick Start with Official Pretrained Weights:")
    print("  from autotimm import YOLOXDetector")
    print(
        '  model = YOLOXDetector(model_name="yolox-s", num_classes=80, pretrained=True, metrics="default")'
    )
    print('  print(model.summary()["formatted"])')
    print(
        "  See examples/computer_vision/yolox_official.py for a full training script.\n"
    )


if __name__ == "__main__":
    main()
