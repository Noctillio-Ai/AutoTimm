---
description: Runnable AutoTimm examples for exporting, validating, quantizing, and serving HuggingFace Hub vision models with ONNX, TorchScript, TensorRT, and FastAPI.
---

# Model Deployment & Export

**Script:** [`examples/huggingface/hf_deployment.py`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/huggingface/hf_deployment.py)

Export HuggingFace Hub models using AutoTimm's native export utilities (`export_to_onnx`, `export_to_torchscript`, `load_export_metadata`, `validate_onnx_export`), apply dynamic INT8 quantization, convert to TensorRT, and serve predictions via FastAPI.

## Native ONNX & TorchScript Export with Embedded Metadata

AutoTimm's export helpers automatically unwrap `torch.compile` (`_orig_mod`) wrappers, embed preprocessing metadata from `TransformConfig` (readable via `load_export_metadata()`), and validate numerical parity:

```python
import torch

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

# Shorthand "timm/..." is normalized automatically; export unwraps compile_model="auto"
model = ImageClassifier(
    backbone="timm/mobilenetv3_small_100.lamb_in1k",
    num_classes=10,
    transform_config=TransformConfig(use_timm_config=True),
    compile_model="auto",
).eval()

dummy_input = torch.randn(1, 3, 224, 224)

# 1. ONNX export + metadata + validation (requires: pip install onnx onnxruntime onnxscript)
export_to_onnx(model, "mobilenet_v3.onnx", dummy_input)
onnx_meta = load_export_metadata("mobilenet_v3.onnx")
assert validate_onnx_export(model, "mobilenet_v3.onnx", dummy_input, rtol=1e-4, atol=1e-4)

session = load_onnx("mobilenet_v3.onnx")
input_name = session.get_inputs()[0].name
outputs = session.run(None, {input_name: dummy_input.numpy()})

# 2. TorchScript export + metadata + validation
scripted = export_to_torchscript(model, "mobilenet_v3.pt", dummy_input, optimize=True)
ts_meta = load_export_metadata("mobilenet_v3.pt")
assert validate_torchscript_export(model, scripted, dummy_input, rtol=1e-4, atol=1e-4)

loaded = load_torchscript("mobilenet_v3.pt")
with torch.inference_mode():
    out = loaded(dummy_input)
```

---

## Dynamic INT8 Quantization (CPU)

Quantization operates on eager modules (`compile_model=False`):

```python
import torch
from torch import nn
from autotimm import ImageClassifier

model = ImageClassifier(
    backbone="hf-hub:timm/resnet18.a1_in1k",
    num_classes=10,
    compile_model=False,
).eval()

quantized_model = torch.quantization.quantize_dynamic(
    model,
    {nn.Linear},
    dtype=torch.qint8,
)
```

---

## Unified CLI Export & TensorRT Conversion

Export any `.ckpt` checkpoint from the command line or build an FP16 TensorRT engine from a dynamic-batch ONNX file:

```bash
# Export Lightning checkpoint to ONNX or TorchScript
autotimm export-onnx --checkpoint best.ckpt --output model.onnx --input-size 224
autotimm export-jit  --checkpoint best.ckpt --output model.pt   --input-size 224

# Convert dynamic-batch ONNX to TensorRT engine
autotimm-flow tensorrt-convert \
    --onnx model.onnx \
    --output model.engine \
    --max-batch-size 8 \
    --fp16
```

---

## FastAPI Serving with `model.predict()`

With `TransformConfig(use_timm_config=True)`, `model.predict(image, return_probs=True)` handles preprocessing directly on PIL Images — no manual transform boilerplate needed:

```python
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

# Run: uvicorn server:app --host 0.0.0.0 --port 8000
```

---

## Target Platform Matrix

| Target | Recommended Format | Key Optimizations |
|--------|--------------------|-------------------|
| **Cloud GPU** | ONNX + TensorRT / PyTorch | FP16 / BF16, dynamic batching, `compile_model="auto"` |
| **Cloud CPU** | ONNX Runtime / TorchScript | INT8 dynamic quantization, small batching |
| **Edge / Mobile** | ONNX / CoreML / TFLite | INT8/FP16, MobileNetV3 / EfficientNet-Lite backbones |

## Run the Example

```bash
python examples/huggingface/hf_deployment.py
```

## Related Examples

- [HuggingFace Hub Models](huggingface-hub.md)
- [Model Ensemble & Distillation](hf_ensemble.md)
- [CLI Export Examples](../utilities/cli.md#export-interpretation-subcommands)
- [ONNX Export User Guide](../../user-guide/deployment/onnx-export.md)
- [TorchScript Export User Guide](../../user-guide/deployment/torchscript-export.md)
