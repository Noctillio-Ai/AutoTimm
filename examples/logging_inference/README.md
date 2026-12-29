# Logging, Inference & Discovery Examples

Experiment tracking, production inference, detailed evaluation, and backbone discovery examples.

## Logging & Evaluation (2 examples)

| Script | Description |
|--------|-------------|
| `multiple_loggers.py` | Combine TensorBoard, CSV, MLflow, and Weights & Biases loggers with `LoggerManager` |
| `detailed_evaluation.py` | Confusion matrix logging (`LoggingConfig`), per-class precision/recall/F1 report |

## Inference (4 examples)

| Script | Description |
|--------|-------------|
| `inference.py` | Inference-only (`metrics=None`) & training (`metrics="default"`), `model.summary()`, direct `model.predict(image_or_path, return_probs=True)`, portable checkpoint loading, batch CSV export |
| `detection_inference.py` | Direct raw-image `ObjectDetector.predict()`, bounding-box visualization, JSON/CSV export |
| `segmentation_inference.py` | Direct raw-image `SemanticSegmentor.predict()` (upsampled masks & logits), color overlays, PNG/JSON export, legend creation |
| `multilabel_inference.py` | Multi-label `ImageClassifier` inference with sigmoid probabilities, thresholding, and CSV export |

## Discovery (1 example)

| Script | Description |
|--------|-------------|
| `backbone_discovery.py` | Explore timm backbones, HF Hub models, YOLOX variants, optimizers, schedulers, and transform presets |

## Quick Start

```bash
# Experiment tracking (TensorBoard, CSV, MLflow, W&B)
python examples/logging_inference/multiple_loggers.py

# Classification inference (raw images, metrics=None, model.summary())
python examples/logging_inference/inference.py

# Explore backbones, optimizers, schedulers, and transform presets
python examples/logging_inference/backbone_discovery.py
```

## See Also

- Older/superseded examples (such as `mlflow_tracking.py`) are archived in [`../deprecated/`](../deprecated/).
