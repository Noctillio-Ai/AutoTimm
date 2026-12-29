---
title: Examples
description: Runnable code examples for AutoTimm — image classification, object detection, segmentation, HuggingFace integration, CLI usage, and more.
---

# Examples

The [`examples/`](https://github.com/Noctillio-Ai/AutoTimm/tree/main/examples) directory contains runnable scripts and YAML configs demonstrating AutoTimm features.

## Examples Organization

```mermaid
graph LR
    A[<b>AutoTimm<br/>Examples</b>] --> B[<b>Getting Started</b><br/>Classification,<br/>ViT fine-tuning]
    A --> C[<b>Computer Vision</b><br/>Detection,<br/>segmentation]
    A --> D[<b>HuggingFace</b><br/>Hub integration,<br/>transfer, export]
    A --> E[<b>Data & Training</b><br/>CSV, HPO, multi-GPU,<br/>auto-tuning]
    A --> F[<b>Understanding</b><br/>GradCAM, attention,<br/>feature maps]
    A --> G[<b>CLI & Utilities</b><br/>YAML configs,<br/>losses, seeding]

    style A fill:#1565C0,stroke:#0D47A1
    style B fill:#1976D2,stroke:#1565C0
    style C fill:#1565C0,stroke:#0D47A1
    style D fill:#1976D2,stroke:#1565C0
    style E fill:#1565C0,stroke:#0D47A1
    style F fill:#1976D2,stroke:#1565C0
    style G fill:#1565C0,stroke:#0D47A1
```

## Quick Reference

### :material-rocket-launch: Getting Started
- **[Classification](tasks/classification.md)** - CIFAR-10, custom folders, ViT fine-tuning, and multi-label CSVs
- **[HuggingFace Hub Basics](integration/huggingface-hub.md)** - Load and use HF Hub backbones across tasks

### :material-bullseye: Computer Vision Tasks
- **[Object Detection](tasks/object-detection.md)** - FCOS, YOLOX, and 4-stage backbones (ConvNeXt, Swin)
- **[Semantic Segmentation](tasks/semantic-segmentation.md)** - DeepLabV3+ and FCN with `loss_fn="combined"`
- **[Instance Segmentation](tasks/instance-segmentation.md)** - FCOS detection + per-instance mask prediction

### :simple-huggingface: HuggingFace Advanced
- **[Model Interpretation](integration/hf_interpretation.md)** - Context-managed GradCAM, ViT attention, metrics
- **[Transfer Learning](integration/hf_transfer_learning.md)** - Two-phase fine-tuning, progressive unfreezing, LLRD
- **[Ensemble & Distillation](integration/hf_ensemble.md)** - Model ensembles and knowledge distillation
- **[Deployment](integration/hf_deployment.md)** - ONNX, TorchScript, quantization, FastAPI serving
- **[Custom Data](utilities/hf_custom_data.md)** - TransformConfig, CSVs, multi-label, data validation
- **[Hyperparameter Tuning](utilities/hf_hyperparameter_tuning.md)** - Optuna integration

### :material-chart-bar: Data, Training & Optimization
- **[Data Handling](utilities/data-handling.md)** - Balanced sampling, `TransformConfig`, `image_backend`
- **[CSV Data Loading](utilities/csv-data-loading.md)** - Classification, detection, semantic & instance segmentation from CSV
- **[Training Utilities](utilities/training-utilities.md)** - Auto-tuning, multi-GPU, presets, `validate_compatibility()`
- **[Logging & Metrics](utilities/logging-metrics.md)** - TensorBoard, MLflow, W&B, CSV, confusion matrices

### :material-console: CLI
- **[CLI Examples](utilities/cli.md)** - `fit`, `validate`, `test`, `predict`, `export-onnx`, `export-jit`, `interpret`

### :material-magnify: Model Understanding
- **[Interpretation Methods](utilities/interpretation.md)** - GradCAM, ViT AttentionRollout/Flow, task adapters, caching
- **[Backbone Utilities](utilities/backbone-utilities.md)** - Discover timm, HF Hub, YOLOX models, optimizers & schedulers

---

## All Active Examples by Category

### :material-rocket-launch: Getting Started

| Script | Description |
|--------|-------------|
| [`getting_started/classify_cifar10.py`](tasks/classification.md#cifar-10-classification) | ResNet-18 on CIFAR-10 with `metrics="default"`, `TransformConfig`, and `TunerConfig` |
| [`getting_started/classify_custom_folder.py`](tasks/classification.md#custom-folder-dataset) | Custom ImageFolder dataset with Albumentations, `image_backend`, and W&B |
| [`getting_started/vit_finetuning.py`](tasks/classification.md#vit-fine-tuning) | Two-phase ViT fine-tuning with `freeze_backbone` and `unfreeze_backbone()` |

### :material-bullseye: Computer Vision Tasks

**Object Detection:**

| Script | Description |
|--------|-------------|
| [`computer_vision/object_detection_coco.py`](tasks/object-detection.md#object-detection-on-coco) | FCOS on COCO supporting 5-stage (ResNet) and 4-stage (ConvNeXt, Swin) backbones |
| [`computer_vision/object_detection_yolox.py`](tasks/object-detection.md#yolox-with-any-timm-backbone) | YOLOX decoupled head with any timm backbone |
| [`computer_vision/yolox_official.py`](tasks/object-detection.md#official-yolox-detector) | Official `YOLOXDetector` with `pretrained=True` weights and YOLOX training recipe |
| [`computer_vision/explore_yolox_models.py`](tasks/object-detection.md#explore-yolox-models) | Inspect official YOLOX model variants, necks, heads, and pretrained availability |

**Segmentation:**

| Script | Description |
|--------|-------------|
| [`computer_vision/semantic_segmentation.py`](tasks/semantic-segmentation.md#basic-example) | DeepLabV3+ / FCN semantic segmentation with `loss_fn="combined"` and rectangular `image_size` |
| [`computer_vision/instance_segmentation.py`](tasks/instance-segmentation.md#basic-example-coco) | Instance segmentation on COCO with 5-stage / 4-stage backbones and mask + bbox mAP |

### :simple-huggingface: HuggingFace Hub Integration

**Core Integration:**

| Script | Description |
|--------|-------------|
| [`huggingface/huggingface_hub_models.py`](integration/huggingface-hub.md#1-introduction-to-hf-hub-models) | HF Hub discovery, `"hf-hub:..."` / `"timm/..."` normalization, and `get_model_source()` |
| [`huggingface/hf_hub_classification.py`](integration/huggingface-hub.md#2-image-classification) | Image classification with HF Hub CNN, ViT, and MobileNet backbones |
| [`huggingface/hf_hub_segmentation.py`](integration/huggingface-hub.md#3-semantic-segmentation) | Semantic segmentation with HF Hub backbones and `loss_fn="combined"` |
| [`huggingface/hf_hub_object_detection.py`](integration/huggingface-hub.md#4-object-detection) | FCOS and YOLOX object detection with HF Hub backbones |
| [`huggingface/hf_hub_instance_segmentation.py`](integration/huggingface-hub.md#5-instance-segmentation) | Instance segmentation with HF Hub backbones |
| [`huggingface/hf_direct_models_lightning.py`](../user-guide/integration/huggingface-transformers-integration.md) | Direct HuggingFace `transformers` models with Lightning |

**Advanced Workflows:**

| Script | Description |
|--------|-------------|
| [`huggingface/hf_interpretation.py`](integration/hf_interpretation.md) | Context-managed GradCAM, ViT AttentionRollout/Flow, IG, and metrics |
| [`huggingface/hf_transfer_learning.py`](integration/hf_transfer_learning.md) | Two-phase fine-tuning, progressive unfreezing, and LLRD |
| [`huggingface/hf_ensemble.py`](integration/hf_ensemble.md) | Simple/weighted ensembles and knowledge distillation |
| [`huggingface/hf_deployment.py`](integration/hf_deployment.md) | `export_to_onnx()`, `export_to_torchscript()`, metadata, quantization, FastAPI |

### :material-chart-bar: Data & Augmentation

| Script | Description |
|--------|-------------|
| [`data_training/balanced_sampling.py`](utilities/data-handling.md#balanced-sampling) | Weighted sampling and macro F1 / confusion matrix for imbalanced data |
| [`data_training/multilabel_classification.py`](tasks/classification.md#multi-label-classification) | Multi-label classification with `MultiLabelImageDataModule` and `multi_label=True` |
| [`data_training/csv_classification.py`](utilities/csv-data-loading.md#csv-classification) | Classification from CSV files with `image_backend` and `metrics="default"` |
| [`data_training/csv_detection.py`](utilities/csv-data-loading.md#csv-object-detection) | Object detection from CSV annotations with rectangular `image_size` |
| [`data_training/csv_segmentation.py`](utilities/csv-data-loading.md#csv-semantic-segmentation) | Semantic segmentation from CSV with `loss_fn="combined"` |
| [`data_training/csv_instance_segmentation.py`](utilities/csv-data-loading.md#csv-instance-segmentation) | Instance segmentation from CSV (no `pycocotools` required) |
| [`data_training/hf_custom_data.py`](utilities/hf_custom_data.md) | Custom datasets, `TransformConfig` presets, multi-label, and data validation |

### :material-cog: Training & Optimization

| Script | Description |
|--------|-------------|
| [`data_training/auto_tuning.py`](utilities/training-utilities.md#auto-tuning) | Automatic LR and batch size finding with `TunerConfig` |
| [`data_training/multi_gpu_training.py`](utilities/training-utilities.md#multi-gpu-training) | Multi-GPU DDP training with `devices=[0, 1]` and mixed precision |
| [`data_training/preset_manager.py`](utilities/training-utilities.md#transform-backend-recommendation) | Task-aware transform backend recommendations, presets, and `image_backend` |
| [`data_training/hf_hyperparameter_tuning.py`](utilities/hf_hyperparameter_tuning.md) | Optuna single- and multi-objective HPO with pruning |

### :material-magnify: Model Interpretation

| Script | Description |
|--------|-------------|
| [`interpretation/interpretation_demo.py`](utilities/interpretation.md#core-interpretation-toolkit) | Context-managed GradCAM, IG, SmoothGrad, ViT attention, task adapters, caching |
| [`interpretation/interpretation_metrics_demo.py`](utilities/interpretation.md#interpretation-metrics) | Deletion/insertion AUC, sensitivity-n, sanity checks, pointing game |
| [`interpretation/interactive_visualization_demo.py`](utilities/interpretation.md#interactive-visualization) | Interactive Plotly heatmaps, comparisons, and standalone HTML reports |
| [`interpretation/comprehensive_interpretation_tutorial.ipynb`](utilities/interpretation.md#comprehensive-tutorial) | End-to-end Jupyter tutorial |

### :material-trending-up: Logging & Evaluation

| Script | Description |
|--------|-------------|
| [`logging_inference/multiple_loggers.py`](utilities/logging-metrics.md#multiple-loggers) | TensorBoard, CSV, MLflow, and Weights & Biases via `LoggerManager` |
| [`logging_inference/detailed_evaluation.py`](utilities/logging-metrics.md#detailed-evaluation) | Per-class precision/recall/F1 report and confusion matrix visualization |

### :material-play-circle: Inference & Discovery

| Script | Description |
|--------|-------------|
| [`logging_inference/inference.py`](../user-guide/inference/classification-inference.md) | Inference with `metrics=None` or `metrics="default"`, raw-image `predict()`, batch export |
| [`logging_inference/multilabel_inference.py`](../user-guide/inference/classification-inference.md#multi-label-inference) | Multi-label inference and per-label sigmoid probabilities |
| [`logging_inference/detection_inference.py`](../user-guide/inference/object-detection-inference.md) | Object detection inference, visualization, and JSON/CSV export |
| [`logging_inference/segmentation_inference.py`](../user-guide/inference/semantic-segmentation-inference.md) | Semantic segmentation inference, overlays, and mask export |
| [`logging_inference/backbone_discovery.py`](utilities/backbone-utilities.md#backbone-discovery) | Explore timm, HF Hub, YOLOX models, optimizers, schedulers, and presets |

### :material-console: CLI

| Config | Description |
|--------|-------------|
| [`cli/classification.yaml`](utilities/cli.md#classification) | CIFAR-10 classification with `metrics: default` and `compile_model: auto` |
| [`cli/classification_csv.yaml`](utilities/cli.md#csv-classification) | CSV classification with custom `MetricConfig` list and multi-logger setup |
| [`cli/detection.yaml`](utilities/cli.md#object-detection) | FCOS object detection on COCO (5-stage & 4-stage backbones) |
| [`cli/segmentation.yaml`](utilities/cli.md#semantic-segmentation) | DeepLabV3+ semantic segmentation on Cityscapes with `loss_fn: combined` |

### :material-cube-send: Deployment & Export

| Script | Description |
|--------|-------------|
| [`deployment/export_to_onnx.py`](../user-guide/deployment/onnx-export.md) | Export models to ONNX with embedded metadata and validation |
| [`deployment/export_to_torchscript.py`](../user-guide/deployment/torchscript-export.md) | Export models to TorchScript for production serving |
| [`deployment/deploy_torchscript_cpp.py`](../user-guide/deployment/cpp-deployment.md) | C++ and mobile deployment workflow |

### :material-wrench: Utilities (Losses & Reproducibility)

| Script | Description |
|--------|-------------|
| [`utilities/custom_loss_functions.py`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/utilities/custom_loss_functions.py) | `LossRegistry`, built-in aliases (`"ce"`, `"combined"`, `"dice"`, `"focal"`), and `register_custom_loss()` |
| [`utilities/reproducibility.py`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/utilities/reproducibility.py) | `seed_everything()`, toggling determinism, and model/trainer seeding options |

---

## Deprecated Examples

Legacy scripts superseded by newer AutoTimm APIs live in [`examples/deprecated/`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/deprecated/README.md) (each emits a `DeprecationWarning`):

| Deprecated Script | Modern Replacement |
|-------------------|--------------------|
| `deprecated/albumentations_cifar10.py` | `getting_started/classify_cifar10.py` & `data_training/preset_manager.py` (`TransformConfig`) |
| `deprecated/albumentations_custom_folder.py` | `getting_started/classify_custom_folder.py` (`TransformConfig` + `image_backend`) |
| `deprecated/performance_optimization_demo.py` | `interpretation/interactive_visualization_demo.py`, `data_training/auto_tuning.py`, `data_training/multi_gpu_training.py` |
| `deprecated/object_detection_rtdetr.py` | `computer_vision/object_detection_coco.py` & `computer_vision/yolox_official.py` |
| `deprecated/object_detection_transformers.py` | `computer_vision/object_detection_coco.py` (native 4-stage Swin/ConvNeXt support) |
| `deprecated/mlflow_tracking.py` | `logging_inference/multiple_loggers.py` |
| `deprecated/hf_hub_lightning_integration.py` | `huggingface/huggingface_hub_models.py` |
| `deprecated/hf_hub_advanced.py` | `huggingface/huggingface_hub_models.py` & `huggingface/hf_transfer_learning.py` |

---

## Running Examples

```bash
# Clone the repository
git clone https://github.com/Noctillio-Ai/AutoTimm.git
cd AutoTimm

# Install AutoTimm with optional dependencies
pip install -e ".[all]"

# Run any example
python examples/getting_started/classify_cifar10.py
```

## Example Categories Summary

- **Getting Started**: 3 examples
- **Computer Vision Tasks**: 6 examples (4 detection, 2 segmentation)
- **HuggingFace Hub**: 10 examples (6 core integration, 4 advanced workflows)
- **Data & Training**: 11 examples (7 data/CSV/augmentation, 4 training/optimization)
- **Model Interpretation**: 4 examples (3 scripts + 1 notebook)
- **Logging, Inference & Discovery**: 7 examples (2 logging/eval, 5 inference/discovery)
- **CLI**: 4 YAML configs
- **Deployment & Export**: 3 examples
- **Utilities**: 2 examples (custom losses, reproducibility)

**Total: 50 active runnable examples and configs**
