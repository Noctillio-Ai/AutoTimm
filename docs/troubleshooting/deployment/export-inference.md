---
description: Troubleshoot AutoTimm TorchScript and ONNX export errors, dynamic shapes, tracing issues, and inference output mismatches.
---

# Export and Inference Issues

Problems with model export and inference.

## ONNX Export Failures

AutoTimm's `export_to_onnx()` and `export_to_torchscript()` automatically unwrap `torch.compile` (`_orig_mod`) wrappers, support both `ObjectDetector(detection_arch="fcos")` and `ObjectDetector(detection_arch="yolox")`, and embed model metadata readable via `load_export_metadata()`.

```python
import autotimm as at  # recommended alias
from autotimm import ImageClassifier, export_to_onnx, load_export_metadata
import torch

# 1. Load checkpoint (compiled models are unwrapped automatically during export)
model = ImageClassifier.load_from_checkpoint("checkpoint.ckpt")

example_input = torch.randn(1, 3, 224, 224)
export_to_onnx(model, "model.onnx", example_input)

# 2. Or use the convenience method (or CLI: `autotimm export-onnx --checkpoint ... --input-size 224`)
model.to_onnx("model.onnx")

# 3. If export fails, try a lower opset version
export_to_onnx(model, "model.onnx", example_input, opset_version=14)

# 4. Validate the export (works on classification, segmentation, detection, and GPU models)
from autotimm.export import validate_onnx_export
is_valid = validate_onnx_export(model, "model.onnx", example_input)

# 5. Inspect embedded metadata
meta = load_export_metadata("model.onnx")

# 6. If ONNX export fails, try TorchScript instead
model.to_torchscript("model.pt")
```

### TensorRT Dynamic Batch Errors

When converting ONNX models with dynamic batch dimensions to TensorRT, use `autotimm-flow tensorrt-convert`, which automatically attaches an `IOptimizationProfile`:

```bash
autotimm-flow tensorrt-convert \
    --onnx model.onnx \
    --output model.engine \
    --max-batch-size 8
```

### Missing ONNX Dependencies

```bash
# Install required packages
pip install onnx onnxruntime onnxscript

# For GPU inference
pip install onnxruntime-gpu
```

## TorchScript Issues

```python
# Some operations don't support TorchScript
# Try tracing instead of scripting
traced_model = torch.jit.trace(model, dummy_input)
traced_model.save("model_traced.pt")

# Or freeze the model
frozen_model = torch.jit.freeze(traced_model)
frozen_model.save("model_frozen.pt")
```

## Inference Optimization

```python
# 1. Compile model for faster inference (PyTorch 2.0+)
import torch
model = torch.compile(model, mode="reduce-overhead")

# 2. Use half precision for inference
model = model.half()
input_tensor = input_tensor.half()

# 3. Disable gradient computation
with torch.inference_mode():
    with torch.cuda.amp.autocast():  # Automatic mixed precision
        outputs = model(inputs)
```

## Classification Inference Issues

### Out of Memory During Inference

**Solutions:**

```python
# 1. Reduce batch size
batch_size = 16

# 2. Use smaller image size
transform = transforms.Resize(224)

# 3. Clear cache between batches
torch.cuda.empty_cache()

# 4. Use CPU for very large images
device = torch.device("cpu")
```

### Slow Inference

**Solutions:**

```python
# 1. Use GPU
device = torch.device("cuda")

# 2. Increase batch size
batch_size = 64

# 3. Use half precision
model = model.half()

# 4. Keep model in memory (don't reload)
```

## Detection Inference Issues

### No Detections

**Solutions:**

```python
# 1. Lower score threshold on the detector
model.score_thresh = 0.1
detections = model.predict("img.jpg")

# 2. Check image is RGB (model.predict() converts PIL/paths to RGB automatically)
from PIL import Image
image = Image.open("img.jpg").convert("RGB")

# 3. Verify model classes
print(f"Model num_classes: {model.num_classes}")
```

### Too Many Duplicate Detections

**Solutions:**

```python
# 1. Lower NMS threshold (stricter)
model = ObjectDetector(backbone="resnet50", num_classes=80, nms_thresh=0.3)

# 2. Increase score threshold
model.score_thresh = 0.5
```

### Missing Small Objects

**Solutions:**

```python
# 1. Use larger image size in TransformConfig / DataModule
from autotimm import TransformConfig
model = ObjectDetector(
    backbone="resnet50",
    num_classes=80,
    transform_config=TransformConfig(image_size=800),
)

# 2. Lower score_thresh for evaluation
```

## Segmentation Inference Issues

### Mask Size Mismatch

**Explanation:** `SemanticSegmentor.predict()` automatically upsamples output logits/masks back to the input tensor's spatial resolution `(H, W)` using bilinear interpolation before argmax.

**If resizing back to an original non-square image size after manual resizing:**

```python
import cv2
mask_resized = cv2.resize(
    mask,
    (original_width, original_height),
    interpolation=cv2.INTER_NEAREST
)
```

## Related Issues

- [Production Deployment](production.md) - Production deployment issues
- [OOM Errors](../performance/oom-errors.md) - Memory problems
- [Slow Training](../performance/slow-training.md) - Performance optimization
