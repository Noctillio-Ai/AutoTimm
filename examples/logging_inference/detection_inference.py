"""Demonstrate object detection model inference and visualization.

This example demonstrates:
- Creating an inference-only ``ObjectDetector`` with ``metrics=None`` (or ``metrics="default"``)
- Portable checkpoint loading via ``ObjectDetector.load_from_checkpoint()``
  (no ``compile_model=False`` required)
- Inspecting model shapes and parameter counts with ``model.summary()``
- Direct raw-image / file-path inference via ``model.predict(image_or_path)``
- Batch prediction, bounding-box visualization, and JSON/CSV export

Usage:
    python examples/logging_inference/detection_inference.py
"""

from __future__ import annotations

import csv
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from autotimm import (
    ObjectDetector,
    TransformConfig,
)

# COCO class names (80 classes)
COCO_CLASSES = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
]


def load_model(
    checkpoint_path: str | Path | None = None,
    backbone: str = "resnet50",
    num_classes: int = 80,
    image_size: int = 640,
    score_thresh: float = 0.3,
) -> ObjectDetector:
    """Load an ObjectDetector model for inference (no metrics required).

    Portable ``load_from_checkpoint()`` restores compiled and uncompiled
    checkpoints transparently without needing ``compile_model=False``.
    """
    transform_config = TransformConfig(
        image_size=image_size,
        use_timm_config=True,
    )

    if checkpoint_path:
        model = ObjectDetector.load_from_checkpoint(
            checkpoint_path,
            metrics=None,
            transform_config=transform_config,
            score_thresh=score_thresh,
        )
    else:
        model = ObjectDetector(
            backbone=backbone,
            num_classes=num_classes,
            metrics=None,
            transform_config=transform_config,
            score_thresh=score_thresh,
            compile_model="auto",
        )

    model.eval()
    return model


def _decode_detections_to_original_size(
    det: dict[str, torch.Tensor],
    original_size: tuple[int, int],
    model_size: tuple[int, int],
    class_names: list[str] | None = None,
) -> list[dict]:
    """Scale predicted boxes from model input size back to original (W, H)."""
    orig_w, orig_h = original_size
    model_h, model_w = model_size
    scale_x = orig_w / model_w
    scale_y = orig_h / model_h

    boxes = det["boxes"].cpu()
    scores = det["scores"].cpu()
    labels = det["labels"].cpu()

    results = []
    for box, score, label in zip(boxes, scores, labels):
        class_idx = int(label.item())
        class_name = class_names[class_idx] if class_names else str(class_idx)
        results.append(
            {
                "class": class_name,
                "class_idx": class_idx,
                "confidence": float(score.item()),
                "bbox": [
                    float(box[0].item() * scale_x),
                    float(box[1].item() * scale_y),
                    float(box[2].item() * scale_x),
                    float(box[3].item() * scale_y),
                ],
            }
        )
    return results


def predict_single_image(
    model: ObjectDetector,
    image_path: str | Path,
    class_names: list[str] | None = None,
) -> list[dict]:
    """Predict objects in a single image using direct raw-image model.predict()."""
    with Image.open(image_path) as img:
        original_size = img.size  # (width, height)

    # ObjectDetector.predict() accepts a file path, PIL Image, numpy array, or tensor
    detections = model.predict(image_path)

    input_size = model.get_data_config().get("input_size", (3, 640, 640))
    return _decode_detections_to_original_size(
        detections[0],
        original_size=original_size,
        model_size=(input_size[-2], input_size[-1]),
        class_names=class_names,
    )


def predict_batch(
    model: ObjectDetector,
    image_paths: list[str | Path],
    class_names: list[str] | None = None,
    batch_size: int = 4,
) -> list[list[dict]]:
    """Run batch prediction on multiple image paths via direct model.predict()."""
    input_size = model.get_data_config().get("input_size", (3, 640, 640))
    model_hw = (input_size[-2], input_size[-1])
    all_results: list[list[dict]] = []

    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i : i + batch_size]
        original_sizes = []
        for p in batch_paths:
            with Image.open(p) as img:
                original_sizes.append(img.size)

        detections = model.predict(batch_paths)
        for det, orig_size in zip(detections, original_sizes):
            all_results.append(
                _decode_detections_to_original_size(
                    det,
                    original_size=orig_size,
                    model_size=model_hw,
                    class_names=class_names,
                )
            )

    return all_results


def visualize_detections(
    image_path: str | Path,
    detections: list[dict],
    output_path: str | Path | None = None,
    threshold: float = 0.0,
    show: bool = False,
) -> Image.Image:
    """Draw bounding boxes and labels on an image."""
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    colors = [
        "#FF0000",
        "#00FF00",
        "#0000FF",
        "#FFFF00",
        "#FF00FF",
        "#00FFFF",
        "#FFA500",
        "#800080",
        "#008000",
        "#000080",
    ]

    for det in detections:
        if det["confidence"] < threshold:
            continue

        bbox = det["bbox"]
        color = colors[det["class_idx"] % len(colors)]
        draw.rectangle(bbox, outline=color, width=3)

        label = f"{det['class']}: {det['confidence']:.2f}"
        text_pos = (bbox[0], max(0.0, bbox[1] - 18))
        text_bbox = draw.textbbox(text_pos, label, font=font)
        draw.rectangle(text_bbox, fill=color)
        draw.text(text_pos, label, fill="white", font=font)

    if output_path:
        image.save(output_path)
        print(f"Saved annotated image to: {output_path}")

    if show:
        image.show()

    return image


def export_to_json(
    detections: list[dict] | list[list[dict]],
    output_path: str | Path,
    image_paths: list[str | Path] | None = None,
) -> None:
    """Export detections to JSON."""
    if image_paths:
        output = {
            "images": [
                {"path": str(path), "detections": dets}
                for path, dets in zip(image_paths, detections)
            ]
        }
    else:
        output = {"detections": detections}

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Saved detections to: {output_path}")


def export_to_csv(
    detections: list[dict] | list[list[dict]],
    output_path: str | Path,
    image_paths: list[str | Path] | None = None,
) -> None:
    """Export detections to CSV."""
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["image_path", "class", "class_idx", "confidence", "x1", "y1", "x2", "y2"]
        )

        if image_paths:
            for path, image_dets in zip(image_paths, detections):
                for det in image_dets:
                    x1, y1, x2, y2 = det["bbox"]
                    writer.writerow(
                        [
                            str(path),
                            det["class"],
                            det["class_idx"],
                            f"{det['confidence']:.4f}",
                            f"{x1:.2f}",
                            f"{y1:.2f}",
                            f"{x2:.2f}",
                            f"{y2:.2f}",
                        ]
                    )
        else:
            for det in detections:
                x1, y1, x2, y2 = det["bbox"]
                writer.writerow(
                    [
                        "",
                        det["class"],
                        det["class_idx"],
                        f"{det['confidence']:.4f}",
                        f"{x1:.2f}",
                        f"{y1:.2f}",
                        f"{x2:.2f}",
                        f"{y2:.2f}",
                    ]
                )

    print(f"Saved detections to: {output_path}")


def main():
    print("=" * 60)
    print("Object Detection Inference Demo")
    print("=" * 60)

    # Load model (pass checkpoint_path="best-detector.ckpt" for real inference)
    model = load_model(
        checkpoint_path=None,
        backbone="resnet50",
        num_classes=80,
        image_size=640,
        score_thresh=0.3,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    print("\n1. Model summary:")
    print(model.summary(input_size=640)["formatted"])

    print("\n2. Direct raw-image inference via model.predict(image_path):")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        demo_path = tmp / "demo_detection.jpg"
        Image.fromarray(np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)).save(
            demo_path
        )

        detections = predict_single_image(model, demo_path, class_names=COCO_CLASSES)
        print(f"   Found {len(detections)} detections on synthetic image")

        visualize_detections(
            demo_path,
            detections,
            output_path=tmp / "demo_output.jpg",
            threshold=0.1,
        )
        export_to_json(detections, tmp / "detections.json")
        export_to_csv(detections, tmp / "detections.csv")

    print("\n" + "=" * 60)
    print("Demo complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
