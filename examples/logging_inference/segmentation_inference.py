"""Demonstrate semantic segmentation model inference and visualization.

This example demonstrates:
- Creating an inference-only ``SemanticSegmentor`` with ``metrics=None``
- Portable checkpoint loading via ``SemanticSegmentor.load_from_checkpoint()``
  (no ``compile_model=False`` required)
- Inspecting model architecture and shapes with ``model.summary()``
- Direct raw-image inference via ``model.predict(image_or_path)`` which
  automatically returns upsampled class masks ``[B, H, W]`` (or upsampled logits
  ``[B, C, H, W]`` with ``return_logits=True``)
- Batch inference, color overlays, PNG/JSON export, and legend generation

Usage:
    python examples/logging_inference/segmentation_inference.py
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from autotimm import (
    SemanticSegmentor,
    TransformConfig,
)

# Cityscapes classes & color palette (19 classes)
CITYSCAPES_CLASSES = [
    "road",
    "sidewalk",
    "building",
    "wall",
    "fence",
    "pole",
    "traffic light",
    "traffic sign",
    "vegetation",
    "terrain",
    "sky",
    "person",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
]

CITYSCAPES_COLORS = [
    (128, 64, 128),
    (244, 35, 232),
    (70, 70, 70),
    (102, 102, 156),
    (190, 153, 153),
    (153, 153, 153),
    (250, 170, 30),
    (220, 220, 0),
    (107, 142, 35),
    (152, 251, 152),
    (70, 130, 180),
    (220, 20, 60),
    (255, 0, 0),
    (0, 0, 142),
    (0, 0, 70),
    (0, 60, 100),
    (0, 80, 100),
    (0, 0, 230),
    (119, 11, 32),
]

# Pascal VOC classes & color palette (21 classes)
VOC_CLASSES = [
    "background",
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "dining table",
    "dog",
    "horse",
    "motorbike",
    "person",
    "potted plant",
    "sheep",
    "sofa",
    "train",
    "tv/monitor",
]

VOC_COLORS = [
    (0, 0, 0),
    (128, 0, 0),
    (0, 128, 0),
    (128, 128, 0),
    (0, 0, 128),
    (128, 0, 128),
    (0, 128, 128),
    (128, 128, 128),
    (64, 0, 0),
    (192, 0, 0),
    (64, 128, 0),
    (192, 128, 0),
    (64, 0, 128),
    (192, 0, 128),
    (64, 128, 128),
    (192, 128, 128),
    (0, 64, 0),
    (128, 64, 0),
    (0, 192, 0),
    (128, 192, 0),
    (0, 64, 128),
]


def load_model(
    checkpoint_path: str | Path | None = None,
    backbone: str = "resnet50",
    num_classes: int = 19,
    head_type: str = "deeplabv3plus",
    image_size: int = 512,
) -> SemanticSegmentor:
    """Load a SemanticSegmentor model for inference (no metrics required).

    Portable ``load_from_checkpoint()`` handles compiled and uncompiled
    checkpoints seamlessly without needing ``compile_model=False``.
    """
    transform_config = TransformConfig(
        image_size=image_size,
        use_timm_config=True,
    )

    if checkpoint_path:
        model = SemanticSegmentor.load_from_checkpoint(
            checkpoint_path,
            metrics=None,
            transform_config=transform_config,
        )
    else:
        model = SemanticSegmentor(
            backbone=backbone,
            num_classes=num_classes,
            head_type=head_type,
            metrics=None,
            transform_config=transform_config,
            compile_model="auto",
        )

    model.eval()
    return model


def predict_single_image(
    model: SemanticSegmentor,
    image_path: str | Path,
    return_probabilities: bool = False,
) -> dict:
    """Predict segmentation mask for a single image via direct model.predict().

    ``SemanticSegmentor.predict()`` automatically preprocesses raw images/paths
    and upsamples outputs to the preprocessed input resolution.
    """
    with Image.open(image_path) as img:
        original_size = img.size  # (width, height)

    if return_probabilities:
        logits = model.predict(image_path, return_logits=True)  # [1, C, H, W]
        probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()
        mask_arr = logits.argmax(dim=1)[0].cpu().numpy()
    else:
        # Default predict() returns upsampled class indices [1, H, W] directly
        mask_arr = model.predict(image_path)[0].cpu().numpy()
        probabilities = None

    # Resize mask back to original image dimensions
    mask_pil = Image.fromarray(mask_arr.astype(np.uint8), mode="L")
    mask_resized = np.array(mask_pil.resize(original_size, Image.NEAREST))

    result = {
        "mask": mask_resized,
        "original_size": original_size,
    }
    if probabilities is not None:
        result["probabilities"] = probabilities
    return result


def predict_batch(
    model: SemanticSegmentor,
    image_paths: list[str | Path],
    batch_size: int = 4,
) -> list[dict]:
    """Run batch prediction on multiple image paths via direct model.predict()."""
    all_results: list[dict] = []

    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i : i + batch_size]
        original_sizes = []
        for p in batch_paths:
            with Image.open(p) as img:
                original_sizes.append(img.size)

        # Returns upsampled class masks [B, H, W]
        masks = model.predict(batch_paths).cpu().numpy()

        for mask_arr, orig_size in zip(masks, original_sizes):
            mask_pil = Image.fromarray(mask_arr.astype(np.uint8), mode="L")
            mask_resized = np.array(mask_pil.resize(orig_size, Image.NEAREST))
            all_results.append({"mask": mask_resized, "original_size": orig_size})

    return all_results


def mask_to_color(
    mask: np.ndarray,
    color_palette: list[tuple[int, int, int]] | None = None,
) -> np.ndarray:
    """Convert class-index mask (H, W) to an RGB color image (H, W, 3)."""
    if color_palette is None:
        rng = np.random.default_rng(42)
        num_classes = int(mask.max()) + 1
        color_palette = [
            tuple(rng.integers(0, 255, size=3).tolist()) for _ in range(num_classes)
        ]

    color_mask = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for class_idx, color in enumerate(color_palette):
        color_mask[mask == class_idx] = color
    return color_mask


def visualize_segmentation(
    image_path: str | Path,
    mask: np.ndarray,
    output_path: str | Path | None = None,
    color_palette: list[tuple[int, int, int]] | None = None,
    alpha: float = 0.5,
    show: bool = False,
) -> Image.Image:
    """Overlay a colorized segmentation mask onto the original image."""
    image_np = np.array(Image.open(image_path).convert("RGB"))
    color_mask = mask_to_color(mask, color_palette)
    blended = (alpha * color_mask + (1 - alpha) * image_np).astype(np.uint8)
    blended_image = Image.fromarray(blended)

    if output_path:
        blended_image.save(output_path)
        print(f"Saved annotated image to: {output_path}")

    if show:
        blended_image.show()

    return blended_image


def export_mask_to_png(
    mask: np.ndarray,
    output_path: str | Path,
    color_palette: list[tuple[int, int, int]] | None = None,
) -> None:
    """Save segmentation mask as a colorized or grayscale PNG."""
    if color_palette:
        Image.fromarray(mask_to_color(mask, color_palette)).save(output_path)
    else:
        Image.fromarray(mask.astype(np.uint8), mode="L").save(output_path)
    print(f"Saved mask to: {output_path}")


def export_to_json(
    mask: np.ndarray | list[np.ndarray],
    output_path: str | Path,
    image_paths: list[str | Path] | None = None,
    class_names: list[str] | None = None,
) -> None:
    """Export per-class pixel coverage statistics to JSON."""

    def compute_stats(m: np.ndarray) -> dict:
        unique, counts = np.unique(m, return_counts=True)
        total_pixels = m.size
        stats = {}
        for cls_idx, count in zip(unique, counts):
            name = (
                class_names[cls_idx]
                if class_names and cls_idx < len(class_names)
                else f"class_{cls_idx}"
            )
            stats[name] = {
                "class_idx": int(cls_idx),
                "pixel_count": int(count),
                "percentage": float(count / total_pixels * 100),
            }
        return stats

    if image_paths:
        output = {
            "images": [
                {"path": str(path), "statistics": compute_stats(m)}
                for path, m in zip(image_paths, mask)
            ]
        }
    else:
        output = {"statistics": compute_stats(mask)}

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Saved statistics to: {output_path}")


def create_legend(
    class_names: list[str],
    color_palette: list[tuple[int, int, int]],
    output_path: str | Path | None = None,
) -> Image.Image:
    """Create a legend image mapping colors to class names."""
    box_size = 30
    padding = 10
    line_height = box_size + padding

    legend = Image.new(
        "RGB", (400, len(class_names) * line_height + padding), color=(255, 255, 255)
    )
    draw = ImageDraw.Draw(legend)
    font = ImageFont.load_default()

    for i, (name, color) in enumerate(zip(class_names, color_palette)):
        y = padding + i * line_height
        draw.rectangle(
            [padding, y, padding + box_size, y + box_size],
            fill=color,
            outline=(0, 0, 0),
        )
        draw.text(
            (padding + box_size + padding, y + 8), name, fill=(0, 0, 0), font=font
        )

    if output_path:
        legend.save(output_path)
        print(f"Saved legend to: {output_path}")

    return legend


def main():
    print("=" * 60)
    print("Semantic Segmentation Inference Demo")
    print("=" * 60)

    num_classes = 19
    model = load_model(
        checkpoint_path=None,  # Pass "best-segmentor.ckpt" for trained weights
        backbone="resnet50",
        num_classes=num_classes,
        head_type="deeplabv3plus",
        image_size=512,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    print("\n1. Model summary:")
    print(model.summary(input_size=512)["formatted"])

    print("\n2. Direct raw-image inference (upsampled mask output):")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        demo_path = tmp / "demo_segmentation.jpg"
        Image.fromarray(np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)).save(
            demo_path
        )

        # Direct upsampled class mask [1, 512, 512]
        raw_mask = model.predict(demo_path)
        print(f"   model.predict(path) shape:              {tuple(raw_mask.shape)}")

        # Upsampled logits [1, 19, 512, 512] when probabilities are needed
        result = predict_single_image(model, demo_path, return_probabilities=True)
        print(f"   Resized mask shape (original H, W):     {result['mask'].shape}")
        print(
            f"   Probabilities shape (C, H, W):          {result['probabilities'].shape}"
        )

        visualize_segmentation(
            demo_path,
            result["mask"],
            output_path=tmp / "overlay.jpg",
            color_palette=CITYSCAPES_COLORS[:num_classes],
            alpha=0.6,
        )
        export_mask_to_png(
            result["mask"],
            tmp / "mask.png",
            color_palette=CITYSCAPES_COLORS[:num_classes],
        )
        export_to_json(
            result["mask"],
            tmp / "statistics.json",
            class_names=CITYSCAPES_CLASSES[:num_classes],
        )
        create_legend(
            CITYSCAPES_CLASSES[:num_classes],
            CITYSCAPES_COLORS[:num_classes],
            tmp / "legend.png",
        )

    print("\n" + "=" * 60)
    print("Demo complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
