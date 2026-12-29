# Deprecated Examples

The examples in this directory have been superseded by newer AutoTimm APIs or consolidated into the primary examples. Each script emits a `DeprecationWarning` and remains here temporarily for backwards reference.

| Deprecated Example | Replacement | Reason |
|---|---|---|
| `albumentations_cifar10.py` | [`../getting_started/classify_cifar10.py`](../getting_started/classify_cifar10.py) & [`../data_training/preset_manager.py`](../data_training/preset_manager.py) | Superseded by `TransformConfig(backend="albumentations", image_backend=...)` |
| `albumentations_custom_folder.py` | [`../getting_started/classify_custom_folder.py`](../getting_started/classify_custom_folder.py) | Superseded by `TransformConfig` + `image_backend="opencv" \| "pil"` directly in custom folder training |
| `performance_optimization_demo.py` | [`../interpretation/interactive_visualization_demo.py`](../interpretation/interactive_visualization_demo.py), [`../data_training/auto_tuning.py`](../data_training/auto_tuning.py), [`../data_training/multi_gpu_training.py`](../data_training/multi_gpu_training.py) | Misplaced interpretation caching/profiling demo; training optimizations are covered in `auto_tuning.py`, `multi_gpu_training.py`, and `compile_model="auto"` |
| `object_detection_rtdetr.py` | [`../computer_vision/object_detection_coco.py`](../computer_vision/object_detection_coco.py) & [`../computer_vision/yolox_official.py`](../computer_vision/yolox_official.py) | Legacy non-`LightningModule` external Hugging Face `transformers` wrapper |
| `object_detection_transformers.py` | [`../computer_vision/object_detection_coco.py`](../computer_vision/object_detection_coco.py) | Superseded by native 4-stage hierarchical backbone support (`swin_tiny_patch4_window7_224`, `convnext_tiny`) and `freeze_backbone` / `unfreeze_backbone()` |
| `mlflow_tracking.py` | [`../logging_inference/multiple_loggers.py`](../logging_inference/multiple_loggers.py) | Consolidated into `multiple_loggers.py` (covers TensorBoard, MLflow, W&B, and CSV) |
| `hf_hub_lightning_integration.py` | [`../huggingface/huggingface_hub_models.py`](../huggingface/huggingface_hub_models.py) & `tests/test_hf_hub_lightning_compatibility.py` | Old verification script duplicating tests and `huggingface_hub_models.py` |
| `hf_hub_advanced.py` | [`../huggingface/huggingface_hub_models.py`](../huggingface/huggingface_hub_models.py) & [`../huggingface/hf_transfer_learning.py`](../huggingface/hf_transfer_learning.py) | Redundant script superseded by focused HF Hub examples |
