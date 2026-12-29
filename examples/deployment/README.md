# Deployment Examples

Export trained AutoTimm models for production deployment with embedded self-describing metadata, automatic `torch.compile` unwrapping, and unified CLI tooling.

## Scripts

| Script | Description |
|--------|-------------|
| `export_to_onnx.py` | Export classifiers and `ObjectDetector(detection_arch="yolox")` to ONNX, inspect metadata with `load_export_metadata()`, validate outputs, dynamic batching, and TensorRT conversion |
| `export_to_torchscript.py` | Export classifiers and YOLOX detectors to TorchScript, read embedded metadata via `load_export_metadata()`, validate outputs, and run batch inference |
| `deploy_torchscript_cpp.py` | Export models with embedded preprocessing metadata and integrate into C++ (LibTorch + OpenCV) and mobile apps |

## Quick Start

```bash
# Install ONNX dependencies
pip install onnx onnxruntime onnxscript

# Run ONNX export examples
python examples/deployment/export_to_onnx.py

# Run TorchScript export examples
python examples/deployment/export_to_torchscript.py

# Export checkpoints directly via the unified CLI
autotimm export-onnx --checkpoint best.ckpt --output model.onnx --input-size 224
autotimm export-jit  --checkpoint best.ckpt --output model.pt   --input-size 224

# Convert dynamic-batch ONNX models to TensorRT
autotimm-flow tensorrt-convert --onnx model.onnx --output model.engine --max-batch-size 8 --fp16
```

## See Also

- [ONNX Export Guide](https://theja-vanka.github.io/AutoTimm/user-guide/deployment/onnx-export/)
- [TorchScript Export Guide](https://theja-vanka.github.io/AutoTimm/user-guide/deployment/torchscript-export/)
- [Production Deployment Guide](https://theja-vanka.github.io/AutoTimm/user-guide/deployment/deployment/)
- Older/superseded examples are archived in [`../deprecated/`](../deprecated/).
