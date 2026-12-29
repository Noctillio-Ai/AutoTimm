---
description: Troubleshoot AutoTimm production deployment issues including latency bottlenecks, Docker environments, and serving errors.
---

# Production Deployment Issues

Issues deploying models to production environments.

## C++ Deployment

### Undefined Symbol Errors

**Solution:** Match LibTorch ABI version:

```bash
# Check compiler version
g++ --version

# Use cxx11-abi for modern compilers
wget https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-latest.zip
```

### CUDA Error: No Kernel Image Available

**Solution:** Match LibTorch CUDA version:

```bash
# Check CUDA version
nvidia-smi

# Download matching LibTorch (e.g., CUDA 11.8)
wget https://download.pytorch.org/libtorch/cu118/libtorch-cxx11-abi-shared-with-deps-latest.zip
```

## iOS Deployment

### Module File Doesn't Exist

**Solution:** Ensure model is in app bundle:
- Check "Copy items if needed" when adding to Xcode
- Verify target membership in Xcode

## Android Deployment

### Native Method Not Found

**Solution:** Update PyTorch Android version:

```gradle
implementation 'org.pytorch:pytorch_android:1.13.1'
implementation 'org.pytorch:pytorch_android_torchvision:1.13.1'
```

## ONNX Deployment

### Export Fails

**Solutions:**

```python
from autotimm import export_to_onnx, export_to_torchscript

# 1. Use AutoTimm's export helper (auto-unwraps Lightning & torch.compile)
export_to_onnx(model, "model.onnx", example_input, opset_version=14)

# 2. Simplify model (requires onnx-simplifier)
export_to_onnx(model, "model.onnx", example_input, simplify=True)

# 3. Use TorchScript instead
export_to_torchscript(model, "model.pt", example_input)
```

## Model Size Optimization

### Exported Model Too Large

**Solutions:**

```python
# 1. Use ONNX Runtime dynamic quantization
from onnxruntime.quantization import QuantType, quantize_dynamic

quantize_dynamic("model.onnx", "model_quantized.onnx", weight_type=QuantType.QUInt8)

# 2. Use smaller backbone
from autotimm import ImageClassifier

model = ImageClassifier(backbone="resnet34", num_classes=10)  # Instead of resnet50

# 3. Use FP16 during inference / TensorRT conversion
```

## Related Issues

- [Export & Inference](export-inference.md) - Export problems
- [Device Errors](../environment/device-errors.md) - Hardware issues
