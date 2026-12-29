"""Export trained models to ONNX for production deployment.

This example demonstrates:
- Basic ONNX export with ``export_to_onnx()`` and ``model.to_onnx()``
- Automatic unwrapping of ``torch.compile()`` (``_orig_mod``) wrappers
- Embedded self-describing metadata and ``load_export_metadata()``
- Exporting ``ObjectDetector(detection_arch="yolox")`` to ONNX
- Export validation and dynamic batch-size inference with ONNX Runtime
- Unified CLI (``autotimm export-onnx``) and TensorRT conversion
  (``autotimm-flow tensorrt-convert --max-batch-size``)

Requirements:
    pip install onnx onnxruntime onnxscript

Usage:
    python examples/deployment/export_to_onnx.py
"""

from __future__ import annotations

import numpy as np
import torch

from autotimm import (
    ImageClassifier,
    ObjectDetector,
    TransformConfig,
    export_to_onnx,
    load_export_metadata,
    load_onnx,
    validate_onnx_export,
)


def example_basic_export_and_metadata():
    """Example 1: Basic ONNX export with embedded self-describing metadata."""
    print("=" * 60)
    print("Example 1: Basic ONNX Export + Embedded Metadata")
    print("=" * 60)

    # TransformConfig attaches backbone normalization stats that are embedded
    # directly into the exported ONNX file's metadata_props.
    model = ImageClassifier(
        backbone="resnet18",
        num_classes=10,
        metrics="default",
        transform_config=TransformConfig(use_timm_config=True),
        compile_model="auto",  # export_to_onnx automatically unwraps _orig_mod
    )
    model.eval()

    example_input = torch.randn(1, 3, 224, 224)
    onnx_path = "resnet18_classifier.onnx"
    export_to_onnx(
        model=model,
        save_path=onnx_path,
        example_input=example_input,
    )

    # Inspect embedded self-describing metadata (task, backbone, num_classes, mean/std, ...)
    metadata = load_export_metadata(onnx_path)
    print("  Embedded ONNX metadata:")
    for key, value in metadata.items():
        print(f"    {key}: {value}")

    # Load and run inference with ONNX Runtime
    session = load_onnx(onnx_path)
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: example_input.numpy()})
    print(f"  Loaded model output shape: {outputs[0].shape}\n")


def example_convenience_and_validation():
    """Example 2: Convenience to_onnx() method and numerical validation."""
    print("=" * 60)
    print("Example 2: model.to_onnx() and Export Validation")
    print("=" * 60)

    model = ImageClassifier(
        backbone="efficientnet_b0",
        num_classes=100,
        compile_model="auto",
    )
    model.eval()

    example_input = torch.randn(1, 3, 224, 224)
    onnx_path = model.to_onnx(
        "efficientnet_classifier.onnx", example_input=example_input
    )
    print(f"  Model exported to: {onnx_path}")

    is_valid = validate_onnx_export(
        original_model=model,
        onnx_path=onnx_path,
        example_input=example_input,
        rtol=1e-4,
        atol=1e-4,
    )
    print(f"  Export validation: {'PASSED' if is_valid else 'FAILED'}\n")


def example_yolox_detector_export():
    """Example 3: Export ObjectDetector(detection_arch='yolox') to ONNX."""
    print("=" * 60)
    print("Example 3: ObjectDetector (YOLOX) ONNX Export")
    print("=" * 60)

    # ObjectDetector supports both FCOS and YOLOX architectures; ONNX export
    # flattens multi-level (cls_outputs, reg_outputs) into named tensors.
    detector = ObjectDetector(
        backbone="resnet18",
        num_classes=20,
        detection_arch="yolox",
        transform_config=TransformConfig(image_size=320, use_timm_config=True),
        compile_model="auto",
    )
    detector.eval()

    example_input = torch.randn(1, 3, 320, 320)
    onnx_path = detector.to_onnx("yolox_detector.onnx", example_input=example_input)

    session = load_onnx(onnx_path)
    output_names = [out.name for out in session.get_outputs()]
    metadata = load_export_metadata(onnx_path)

    print(f"  Exported YOLOX detector to: {onnx_path}")
    print(f"  Flattened ONNX outputs:     {output_names}")
    print(f"  Embedded metadata task:     {metadata.get('task')}\n")


def example_dynamic_batch():
    """Example 4: Dynamic batch-size inference."""
    print("=" * 60)
    print("Example 4: Dynamic Batch Size")
    print("=" * 60)

    model = ImageClassifier(backbone="resnet18", num_classes=10, compile_model="auto")
    model.eval()

    example_input = torch.randn(1, 3, 224, 224)
    onnx_path = "dynamic_batch_model.onnx"
    export_to_onnx(model, onnx_path, example_input)

    session = load_onnx(onnx_path)
    input_name = session.get_inputs()[0].name

    for batch_size in [1, 4, 8]:
        test_input = np.random.randn(batch_size, 3, 224, 224).astype(np.float32)
        outputs = session.run(None, {input_name: test_input})
        print(f"  Batch size {batch_size}: output shape {outputs[0].shape}")
    print()


def example_cli_and_tensorrt():
    """Example 5: Unified CLI export and TensorRT conversion."""
    print("=" * 60)
    print("Example 5: Unified CLI & TensorRT Conversion")
    print("=" * 60)

    print(
        """
# 1. Export any checkpoint directly via the unified AutoTimm CLI:
autotimm export-onnx \\
    --checkpoint best-model.ckpt \\
    --output model.onnx \\
    --input-size 224

# 2. Convert dynamic-batch ONNX models to a TensorRT engine:
#    autotimm-flow tensorrt-convert automatically attaches an IOptimizationProfile
#    whenever the ONNX model has dynamic batch dimensions.
autotimm-flow tensorrt-convert \\
    --onnx model.onnx \\
    --output model.engine \\
    --max-batch-size 8 \\
    --fp16
"""
    )


def example_production_inference():
    """Example 6: Standalone production inference with ONNX Runtime."""
    print("=" * 60)
    print("Example 6: Standalone Production Inference")
    print("=" * 60)

    print(
        """
import json
import numpy as np
import onnx
import onnxruntime as ort

# Optional: read embedded preprocessing metadata without AutoTimm installed
onnx_model = onnx.load("resnet18_classifier.onnx")
meta_raw = next(
    (p.value for p in onnx_model.metadata_props if p.key == "autotimm_metadata"),
    "{}",
)
metadata = json.loads(meta_raw)

# Run inference with ONNX Runtime
session = ort.InferenceSession("resnet18_classifier.onnx")
input_name = session.get_inputs()[0].name
image = np.random.randn(1, 3, 224, 224).astype(np.float32)

logits = session.run(None, {input_name: image})[0]
probs = np.exp(logits - logits.max(axis=1, keepdims=True))
probs /= probs.sum(axis=1, keepdims=True)
print(f"Predicted class: {np.argmax(probs, axis=1)[0]} ({probs.max():.2%})")
"""
    )


def main():
    """Run all ONNX export examples."""
    print("\n" + "=" * 60)
    print("AutoTimm ONNX Export Examples")
    print("=" * 60 + "\n")

    example_basic_export_and_metadata()
    example_convenience_and_validation()
    example_yolox_detector_export()
    example_dynamic_batch()
    example_cli_and_tensorrt()
    example_production_inference()

    print("=" * 60)
    print("All ONNX export examples completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
