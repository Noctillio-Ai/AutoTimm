# Computer Vision Tasks

Object detection, semantic segmentation, and instance segmentation examples powered by AutoTimm.

## Object Detection (4 examples)

- **`object_detection_coco.py`** - FCOS anchor-free detection on COCO with 5-stage (ResNet) or 4-stage (`convnext_tiny`, `swin_tiny_patch4_window7_224`) backbones, `metrics="default"`, rectangular `image_size`, `model.summary()`, and raw-image `model.predict()`
- **`object_detection_yolox.py`** - YOLOX decoupled head with any timm backbone (`ObjectDetector(detection_arch="yolox")`)
- **`yolox_official.py`** - Official YOLOX (`YOLOXDetector`) with pretrained CSPDarknet + YOLOXPAFPN weights (`pretrained=True`) and `metrics="default"`
- **`explore_yolox_models.py`** - Inspect YOLOX model variants, pretrained availability, backbones, necks, and heads

## Segmentation (2 examples)

- **`semantic_segmentation.py`** - DeepLabV3+ / FCN semantic segmentation with `loss_fn="combined"`, `metrics="default"`, rectangular `image_size=(384, 512)`, and `image_backend`
- **`instance_segmentation.py`** - Instance segmentation with ResNet / 4-stage (`convnext_tiny`, `swin_tiny_patch4_window7_224`) backbones, dual mask + bbox mAP metrics, and raw-image `model.predict()`

## Quick Start

```bash
# Object detection with a 4-stage ConvNeXt or Swin backbone
python examples/computer_vision/object_detection_coco.py --backbone convnext_tiny

# Official pretrained YOLOX-S
python examples/computer_vision/yolox_official.py --model-name yolox-s

# Explore available YOLOX variants
python examples/computer_vision/explore_yolox_models.py

# Semantic segmentation
python examples/computer_vision/semantic_segmentation.py
```

## Supported Architectures

- **Detection**: FCOS, YOLOX head (any timm backbone, including 4-stage ConvNeXt/Swin), Official YOLOX (`yolox-nano` through `yolox-x`)
- **Segmentation**: DeepLabV3+, FCN, FCOS + ROIAlign Mask Head (instance segmentation)

## Deprecated Examples

Legacy detection scripts (`object_detection_rtdetr.py`, `object_detection_transformers.py`) have been moved to [`../deprecated/`](../deprecated/). Use `object_detection_coco.py` with 4-stage transformer/ConvNeXt backbones instead.
