---
description: Guide to running inference, batch prediction, visualization, and model export with trained AutoTimm vision models.
---

# Inference

This guide covers how to use trained AutoTimm models for inference and prediction.

## Inference Pipeline

### Load & Preprocess

```mermaid
graph LR
    A[Trained Model] --> B[Load Checkpoint]
    B --> C[Set Eval Mode]
    C --> D[Preprocess Image<br/>Resize + Normalize + Tensor]
    D --> E{Task-Specific<br/>Inference}

    style A fill:#1565C0,stroke:#0D47A1
    style B fill:#1976D2,stroke:#1565C0
    style C fill:#1976D2,stroke:#1565C0
    style D fill:#1976D2,stroke:#1565C0
    style E fill:#FF9800,stroke:#F57C00
```

### Task-Specific Output

```mermaid
graph LR
    A[Forward Pass] --> B1[Classification<br/>Softmax → Top-K]
    A --> B2[Multi-Label<br/>Sigmoid → Threshold]
    A --> B3[Detection<br/>Decode → NMS]
    A --> B4[Segmentation<br/>Argmax → Mask]
    B1 --> C[Results]
    B2 --> C
    B3 --> C
    B4 --> C

    style A fill:#1565C0,stroke:#0D47A1
    style B1 fill:#1976D2,stroke:#1565C0
    style B2 fill:#1976D2,stroke:#1565C0
    style B3 fill:#1976D2,stroke:#1565C0
    style B4 fill:#1976D2,stroke:#1565C0
    style C fill:#4CAF50,stroke:#388E3C
```

## Quick Links

- **[Classification Inference](classification-inference.md)** - Image classification model inference
- **[Object Detection Inference](object-detection-inference.md)** - Object detection model inference
- **[Semantic Segmentation Inference](semantic-segmentation-inference.md)** - Semantic segmentation model inference
- **[Model Export](model-export.md)** - Export to TorchScript, ONNX, and quantization

---

## Quick Start

All AutoTimm task models expose a unified `model.predict()` method that accepts a file path (`str` / `Path`), `PIL.Image`, `np.ndarray`, `torch.Tensor`, or a list of images directly. It runs in temporary eval + inference mode without mutating `model.training`. Checkpoints also automatically embed `class_names`, `image_size`, and `data_config` at training start and adapt `torch.compile` (`_orig_mod.`) weights seamlessly on load.

### Classification

```python
import autotimm as at  # recommended alias

model = at.ImageClassifier.load_from_checkpoint("checkpoint.ckpt")

# Direct inference from path, PIL Image, numpy array, tensor, or list
probs = model.predict("test.jpg", return_probs=True)  # shape: [1, num_classes]
predicted_class = probs.argmax(dim=1).item()
```

### Multi-Label Classification

```python
import autotimm as at

model = at.ImageClassifier.load_from_checkpoint("multilabel.ckpt")

# return_probs=True applies sigmoid automatically for multi_label=True
probs = model.predict("test.jpg", return_probs=True).squeeze(0)
predicted = (probs > 0.5).nonzero().squeeze(-1).tolist()
```

### Object Detection

```python
import autotimm as at

model = at.ObjectDetector.load_from_checkpoint("detector.ckpt")

# Returns list[dict] with 'boxes', 'scores', 'labels' per image
detections = model.predict("test.jpg")
```

### Semantic & Instance Segmentation

```python
import autotimm as at

# Semantic segmentation (upsamples mask/logits back to input resolution)
seg_model = at.SemanticSegmentor.load_from_checkpoint("segmentor.ckpt")
mask = seg_model.predict("street.jpg")  # [1, H, W] class indices

# Instance segmentation
inst_model = at.InstanceSegmentor.load_from_checkpoint("instance.ckpt")
instances = inst_model.predict("street.jpg")  # list[dict] with boxes, scores, labels, masks
```

### Model Export

```python
import torch
import autotimm as at

example = torch.randn(1, 3, 224, 224)

# TorchScript (embeds metadata in _extra_files["autotimm_metadata.json"])
at.export_to_torchscript(model, "model.pt", example_input=example)

# ONNX (embeds metadata in metadata_props["autotimm_metadata"])
at.export_to_onnx(model, "model.onnx", example_input=example)

# Inspect embedded metadata from either format
meta = at.load_export_metadata("model.onnx")
```

---

## Performance Tips

| Optimization | Speed Gain | When to Use |
|--------------|------------|-------------|
| Batch processing | 2-5x | Multiple images |
| GPU inference | 10-50x | GPU available |
| FP16 precision | 2-3x | Tensor core GPUs |
| TorchScript | 10-20% | Production |
| ONNX Runtime | 20-40% | Cross-platform |

**Checklist:**

- Use `model.eval()` before inference
- Wrap predictions in `torch.inference_mode()`
- Process multiple images in batches
- Use GPU when available

---

## Detailed Guides

- **[Classification Inference](classification-inference.md)** - Single/batch prediction, top-K, multi-label, pipelines
- **[Object Detection Inference](object-detection-inference.md)** - Bounding boxes, visualization, NMS tuning
- **[Model Export](model-export.md)** - TorchScript, ONNX, quantization
