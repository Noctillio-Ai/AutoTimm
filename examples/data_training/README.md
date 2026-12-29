# Data & Training Optimization

Examples covering CSV data loading, multi-label classification, imbalanced datasets, transform presets, auto-tuning, multi-GPU training, and Optuna hyperparameter optimization.

## Data Loading & Augmentation (7 examples)

- **`csv_classification.py`** - Single-label classification from CSV with `image_backend`, `balanced_sampling`, `metrics="default"`, `model.summary()`, and raw-image `model.predict()`
- **`csv_detection.py`** - Object detection from CSV with rectangular `image_size=(384, 512)`, `image_backend="opencv"`, and `metrics="default"`
- **`csv_segmentation.py`** - Semantic segmentation from CSV with `loss_fn="combined"`, `image_backend="pil"`, rectangular `image_size`, and `metrics="default"`
- **`csv_instance_segmentation.py`** - Instance segmentation from CSV (no `pycocotools` required) with `image_backend`, rectangular `image_size`, and `metrics="default"`
- **`multilabel_classification.py`** - Multi-label classification with `MultiLabelImageDataModule`, `ImageClassifier(..., multi_label=True, metrics="default")`, and sigmoid inference
- **`balanced_sampling.py`** - Weighted random sampling (`balanced_sampling=True`) and custom per-class metrics (`MetricManager`) for class-imbalanced datasets
- **`preset_manager.py`** - Choosing transform backends (`torchvision` vs. `albumentations`), presets, and `image_backend` (`"auto" | "pil" | "opencv"`) with `recommend_backend()` and `TransformConfig`

## Training & Optimization (4 examples)

- **`auto_tuning.py`** - Automatic learning rate and batch size finding with `TunerConfig`
- **`multi_gpu_training.py`** - Multi-GPU DDP training, explicit `devices=[0, 1]`, gradient accumulation, and mixed precision
- **`hf_custom_data.py`** - End-to-end guide for custom data, augmentation presets, imbalanced data, multi-label, and dataset quality validation with Hugging Face Hub backbones
- **`hf_hyperparameter_tuning.py`** - Automated hyperparameter optimization with Optuna (single-objective, multi-objective, pruning)

## Quick Start

```bash
# Runnable synthetic CSV demos (no external dataset required)
python examples/data_training/csv_classification.py
python examples/data_training/csv_detection.py
python examples/data_training/csv_segmentation.py
python examples/data_training/csv_instance_segmentation.py
python examples/data_training/multilabel_classification.py

# Transform backend & image_backend recommendations
python examples/data_training/preset_manager.py

# Automatic LR / batch size tuning
python examples/data_training/auto_tuning.py
```

## Deprecated Examples

Superseded scripts (`albumentations_cifar10.py`, `albumentations_custom_folder.py`, and `performance_optimization_demo.py`) have been moved to [`../deprecated/`](../deprecated/).
