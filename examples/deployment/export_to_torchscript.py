"""Export trained models to TorchScript for production deployment.

This example demonstrates:
- Basic TorchScript export with ``export_to_torchscript()`` and ``model.to_torchscript()``
- Embedded self-describing metadata and ``load_export_metadata()``
- Automatic unwrapping of ``torch.compile()`` (``_orig_mod``) wrappers
- Exporting ``ObjectDetector(detection_arch="yolox")`` to TorchScript
- Export validation, dynamic batch sizes, and optimization flags
- Unified CLI export (``autotimm export-jit``)

Usage:
    python examples/deployment/export_to_torchscript.py
"""

from __future__ import annotations

import torch

from autotimm import (
    ImageClassifier,
    ObjectDetector,
    TransformConfig,
    export_to_torchscript,
    load_export_metadata,
    load_torchscript,
    validate_torchscript_export,
)


def example_basic_export_and_metadata():
    """Example 1: Basic TorchScript export with embedded metadata."""
    print("=" * 60)
    print("Example 1: Basic TorchScript Export + Embedded Metadata")
    print("=" * 60)

    # export_to_torchscript automatically unwraps torch.compile'd _orig_mod
    # modules and embeds self-describing metadata in TorchScript extra files.
    model = ImageClassifier(
        backbone="resnet18",
        num_classes=10,
        metrics="default",
        transform_config=TransformConfig(use_timm_config=True),
        compile_model="auto",
    )
    model.eval()

    example_input = torch.randn(1, 3, 224, 224)
    ts_path = "resnet18_classifier.pt"
    export_to_torchscript(
        model=model,
        save_path=ts_path,
        example_input=example_input,
        method="trace",
    )

    # Read back embedded metadata (task, backbone, num_classes, preprocessing stats)
    metadata = load_export_metadata(ts_path)
    print("  Embedded TorchScript metadata:")
    for key, value in metadata.items():
        print(f"    {key}: {value}")

    loaded_model = load_torchscript(ts_path)
    with torch.inference_mode():
        output = loaded_model(example_input)
    print(f"  Loaded model output shape: {output.shape}\n")


def example_convenience_and_validation():
    """Example 2: Convenience to_torchscript() method and numerical validation."""
    print("=" * 60)
    print("Example 2: model.to_torchscript() and Export Validation")
    print("=" * 60)

    model = ImageClassifier(
        backbone="efficientnet_b0",
        num_classes=100,
        compile_model="auto",
    )
    model.eval()

    example_input = torch.randn(1, 3, 224, 224)
    scripted_model = model.to_torchscript(
        "efficientnet_classifier.pt",
        example_input=example_input,
    )

    is_valid = validate_torchscript_export(
        original_model=model,
        scripted_model=scripted_model,
        example_input=example_input,
        rtol=1e-5,
        atol=1e-5,
    )
    print(f"  Export validation: {'PASSED' if is_valid else 'FAILED'}\n")


def example_yolox_detector_export():
    """Example 3: Export ObjectDetector(detection_arch='yolox') to TorchScript."""
    print("=" * 60)
    print("Example 3: ObjectDetector (YOLOX) TorchScript Export")
    print("=" * 60)

    detector = ObjectDetector(
        backbone="resnet18",
        num_classes=20,
        detection_arch="yolox",
        transform_config=TransformConfig(image_size=320, use_timm_config=True),
        compile_model="auto",
    )
    detector.eval()

    example_input = torch.randn(1, 3, 320, 320)
    ts_path = "yolox_detector.pt"
    export_to_torchscript(
        model=detector,
        save_path=ts_path,
        example_input=example_input,
    )

    loaded = load_torchscript(ts_path)
    with torch.inference_mode():
        outputs = loaded(example_input)

    metadata = load_export_metadata(ts_path)
    print(f"  Exported YOLOX detector to: {ts_path}")
    print(f"  Number of flattened output tensors: {len(outputs)}")
    print(f"  Embedded metadata task: {metadata.get('task')}\n")


def example_batch_and_optimization():
    """Example 4: Batch inference and optimization options."""
    print("=" * 60)
    print("Example 4: Batch Inference & Optimization Options")
    print("=" * 60)

    model = ImageClassifier(backbone="resnet18", num_classes=10, compile_model="auto")
    model.eval()

    example_input = torch.randn(1, 3, 224, 224)

    # Default: optimize=True applies inference graph optimizations
    export_to_torchscript(
        model=model,
        save_path="optimized_model.pt",
        example_input=example_input,
        optimize=True,
    )
    # Optional: optimize=False keeps the unoptimized graph for debugging
    export_to_torchscript(
        model=model,
        save_path="debug_model.pt",
        example_input=example_input,
        optimize=False,
    )

    loaded_model = load_torchscript("optimized_model.pt")
    with torch.inference_mode():
        output = loaded_model(torch.randn(8, 3, 224, 224))
    print(f"  Batch-8 inference output shape: {output.shape}\n")


def example_cli_and_production():
    """Example 5: Unified CLI export and standalone production inference."""
    print("=" * 60)
    print("Example 5: Unified CLI & Production Inference")
    print("=" * 60)

    print(
        """
# Export any checkpoint directly via the unified AutoTimm CLI:
autotimm export-jit \\
    --checkpoint best-model.ckpt \\
    --output model.pt \\
    --input-size 224

# Portable checkpoint loading in Python (no compile_model=False needed):
#   model = ImageClassifier.load_from_checkpoint("best-model.ckpt")
#   model.to_torchscript("model.pt")

# Standalone production inference (no AutoTimm dependency):
import torch

model = torch.jit.load("resnet18_classifier.pt")
model.eval()

with torch.inference_mode():
    logits = model(torch.randn(1, 3, 224, 224))
    probs = torch.softmax(logits, dim=1)
    print(f"Predicted class: {probs.argmax(dim=1).item()} ({probs.max().item():.2%})")
"""
    )


def main():
    """Run all TorchScript export examples."""
    print("\n" + "=" * 60)
    print("AutoTimm TorchScript Export Examples")
    print("=" * 60 + "\n")

    example_basic_export_and_metadata()
    example_convenience_and_validation()
    example_yolox_detector_export()
    example_batch_and_optimization()
    example_cli_and_production()

    print("=" * 60)
    print("All TorchScript export examples completed successfully!")
    print("See also: docs/user-guide/deployment/torchscript-export.md")
    print("=" * 60)


if __name__ == "__main__":
    main()
