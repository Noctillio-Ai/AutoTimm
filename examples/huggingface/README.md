# HuggingFace Hub Integration

Examples for using HuggingFace Hub models (`"hf-hub:timm/..."` and shorthand `"timm/..."`) with AutoTimm across all vision tasks, interpretation, transfer learning, ensembling, and deployment.

## Task & Integration Examples (6 scripts)

| Script | Description |
|--------|-------------|
| `huggingface_hub_models.py` | Discover HF Hub models (`list_hf_hub_backbones`), automatic `"hf-hub:..."` / `"timm/..."` normalization, `get_model_source()`, and classification training |
| `hf_hub_classification.py` | Classification with HF Hub CNNs, Vision Transformers, and edge backbones (`metrics="default"`, `compile_model="auto"`) |
| `hf_hub_object_detection.py` | Object detection (`ObjectDetector` with FCOS and YOLOX) using HF Hub backbones |
| `hf_hub_segmentation.py` | Semantic segmentation (`DeepLabV3+` & `FCN`, `loss_fn="combined"`) using HF Hub backbones |
| `hf_hub_instance_segmentation.py` | Instance segmentation (`InstanceSegmentor`) with HF Hub backbones |
| `hf_direct_models_lightning.py` | Using HuggingFace `transformers` vision models (`ViTModel`, `DeiTModel`) directly with PyTorch Lightning |

## Advanced Workflows (4 scripts)

| Script | Description |
|--------|-------------|
| `hf_interpretation.py` | Context-managed `GradCAM` / `GradCAM++`, working ViT `AttentionRollout` / `AttentionFlow`, `IntegratedGradients`, `ExplanationMetrics`, and Plotly visualization |
| `hf_transfer_learning.py` | Two-phase freeze/unfreeze, progressive unfreezing, and layer-wise learning rate decay (LLRD) |
| `hf_ensemble.py` | Simple & weighted model ensembles and teacher-student knowledge distillation |
| `hf_deployment.py` | `export_to_onnx()`, `export_to_torchscript()`, `load_export_metadata()`, dynamic INT8 quantization, unified CLI, TensorRT conversion, and FastAPI serving |

## Quick Start

```bash
# Discover HF Hub models and name normalization
python examples/huggingface/huggingface_hub_models.py

# Interpret HF Hub CNN and ViT models
python examples/huggingface/hf_interpretation.py

# Export HF Hub models to ONNX / TorchScript with embedded metadata
python examples/huggingface/hf_deployment.py
```

## See Also

- Older/superseded examples (`hf_hub_lightning_integration.py`, `hf_hub_advanced.py`) are archived in [`../deprecated/`](../deprecated/).
