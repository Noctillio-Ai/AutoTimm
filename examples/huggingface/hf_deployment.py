"""Example: Model Deployment & Export for HuggingFace Hub Models.

Demonstrates production deployment techniques with AutoTimm's native export APIs:
- ONNX export with ``export_to_onnx()``, embedded metadata via ``load_export_metadata()``,
  and validation via ``validate_onnx_export()``
- TorchScript export with ``export_to_torchscript()`` and ``load_export_metadata()``
- Automatic ``torch.compile`` (``_orig_mod``) unwrapping during export
- Dynamic INT8 quantization for CPU inference
- Unified CLI export (``autotimm export-onnx``, ``autotimm export-jit``) and
  TensorRT conversion (``autotimm-flow tensorrt-convert --max-batch-size``)
- FastAPI serving template using ``TransformConfig`` + ``model.predict(image, return_probs=True)``

Requirements:
    pip install onnx onnxruntime onnxscript  # For ONNX export/inference

Usage:
    python examples/huggingface/hf_deployment.py
"""

from __future__ import annotations

import time
from pathlib import Path

import torch
from torch import nn

from autotimm import (
    ImageClassifier,
    TransformConfig,
    export_to_onnx,
    export_to_torchscript,
    load_export_metadata,
    load_onnx,
    load_torchscript,
    validate_onnx_export,
    validate_torchscript_export,
)

try:
    import onnx  # noqa: F401
    import onnxruntime  # noqa: F401

    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False


def create_sample_input(batch_size: int = 1) -> torch.Tensor:
    return torch.randn(batch_size, 3, 224, 224)


def example_1_onnx_export(out_dir: Path):
    """Example 1: Export HF Hub model to ONNX with embedded metadata & validation."""
    if not ONNX_AVAILABLE:
        print(
            "\nSkipping ONNX export (install: pip install onnx onnxruntime onnxscript)"
        )
        return

    print("=" * 80)
    print("Example 1: ONNX Export with Embedded Metadata")
    print("=" * 80)

    # Shorthand "timm/..." is normalized automatically; export_to_onnx unwraps
    # torch.compile'd _orig_mod wrappers and embeds preprocessing metadata.
    model = ImageClassifier(
        backbone="timm/mobilenetv3_small_100.lamb_in1k",
        num_classes=10,
        transform_config=TransformConfig(use_timm_config=True),
        compile_model="auto",
    )
    model.eval()

    dummy_input = create_sample_input()
    output_path = out_dir / "mobilenet_v3.onnx"
    export_to_onnx(model, output_path, dummy_input)

    metadata = load_export_metadata(output_path)
    print(
        f"Exported: {output_path} ({output_path.stat().st_size / 1024 / 1024:.2f} MB)"
    )
    print(f"Embedded metadata keys: {list(metadata.keys())}")

    is_valid = validate_onnx_export(
        model, output_path, dummy_input, rtol=1e-4, atol=1e-4
    )
    print(f"Numerical validation:   {'PASSED' if is_valid else 'FAILED'}")

    session = load_onnx(output_path)
    input_name = session.get_inputs()[0].name
    start = time.perf_counter()
    outputs = session.run(None, {input_name: dummy_input.numpy()})
    onnx_ms = (time.perf_counter() - start) * 1000
    print(f"ONNX Runtime output:    shape={outputs[0].shape} ({onnx_ms:.2f} ms)")


def example_2_torchscript_export(out_dir: Path):
    """Example 2: Export HF Hub model to TorchScript with embedded metadata."""
    print("\n" + "=" * 80)
    print("Example 2: TorchScript Export with Embedded Metadata")
    print("=" * 80)

    model = ImageClassifier(
        backbone="hf-hub:timm/efficientnet_b0.ra_in1k",
        num_classes=10,
        transform_config=TransformConfig(use_timm_config=True),
        compile_model="auto",
    )
    model.eval()

    dummy_input = create_sample_input()
    output_path = out_dir / "efficientnet_b0.pt"
    scripted = export_to_torchscript(model, output_path, dummy_input, optimize=True)

    metadata = load_export_metadata(output_path)
    is_valid = validate_torchscript_export(
        model, scripted, dummy_input, rtol=1e-4, atol=1e-4
    )
    loaded = load_torchscript(output_path)
    with torch.inference_mode():
        out = loaded(dummy_input)

    print(
        f"Exported: {output_path} ({output_path.stat().st_size / 1024 / 1024:.2f} MB)"
    )
    print(f"Embedded metadata backbone: {metadata.get('backbone')}")
    print(
        f"Validation: {'PASSED' if is_valid else 'FAILED'} | output shape={tuple(out.shape)}"
    )


def example_3_dynamic_quantization(out_dir: Path):
    """Example 3: Dynamic INT8 quantization for CPU inference."""
    print("\n" + "=" * 80)
    print("Example 3: Dynamic Quantization (INT8)")
    print("=" * 80)

    model = ImageClassifier(
        backbone="hf-hub:timm/resnet18.a1_in1k",
        num_classes=10,
        compile_model=False,  # Quantization operates on eager modules
    )
    model.eval()

    fp32_path = out_dir / "resnet18_fp32.pt"
    int8_path = out_dir / "resnet18_int8.pt"
    torch.save(model.state_dict(), fp32_path)

    quantized_model = torch.quantization.quantize_dynamic(
        model,
        {nn.Linear},
        dtype=torch.qint8,
    )
    torch.save(quantized_model.state_dict(), int8_path)

    print(f"FP32 state_dict: {fp32_path.stat().st_size / 1024 / 1024:.2f} MB")
    print(f"INT8 state_dict: {int8_path.stat().st_size / 1024 / 1024:.2f} MB")

    dummy_input = create_sample_input()
    with torch.inference_mode():
        out = quantized_model(dummy_input)
    print(f"Quantized output shape: {tuple(out.shape)}")


def example_4_cli_tensorrt_and_fastapi():
    """Example 4: Unified CLI, TensorRT conversion, and FastAPI serving template."""
    print("\n" + "=" * 80)
    print("Example 4: Unified CLI, TensorRT & FastAPI Serving")
    print("=" * 80)

    print(
        """
# 1. Unified CLI export from any Lightning checkpoint:
autotimm export-onnx --checkpoint best.ckpt --output model.onnx --input-size 224
autotimm export-jit  --checkpoint best.ckpt --output model.pt   --input-size 224

# 2. Convert dynamic-batch ONNX to TensorRT engine:
autotimm-flow tensorrt-convert \\
    --onnx model.onnx \\
    --output model.engine \\
    --max-batch-size 8 \\
    --fp16

# 3. Minimal FastAPI server using TransformConfig + direct model.predict():
import io
import torch
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image
from autotimm import ImageClassifier, TransformConfig

app = FastAPI(title="AutoTimm HF Hub API")
model = ImageClassifier(
    backbone="hf-hub:timm/mobilenetv3_small_100.lamb_in1k",
    num_classes=1000,
    transform_config=TransformConfig(use_timm_config=True),
    compile_model="auto",
).eval()

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image = Image.open(io.BytesIO(await file.read())).convert("RGB")
    probs = model.predict(image, return_probs=True)[0]
    top5_prob, top5_idx = torch.topk(probs, 5)
    return JSONResponse({
        "predictions": [
            {"class": int(idx), "probability": float(prob)}
            for prob, idx in zip(top5_prob, top5_idx)
        ]
    })
"""
    )


def main():
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)

    example_1_onnx_export(out_dir)
    example_2_torchscript_export(out_dir)
    example_3_dynamic_quantization(out_dir)
    example_4_cli_tensorrt_and_fastapi()


if __name__ == "__main__":
    main()
