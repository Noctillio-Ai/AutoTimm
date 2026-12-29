"""Choose transform backends, presets, and image decoding backends with the preset manager.

This example demonstrates:
- Getting task-aware recommendations via ``recommend_backend()``
- Converting recommendations to ``TransformConfig`` with ``image_backend``
  (``"auto" | "pil" | "opencv"``) and square or rectangular ``image_size``
- Discovering presets with ``list_transform_presets()``
- Comparing torchvision vs. Albumentations via ``compare_backends()``

Usage:
    python examples/data_training/preset_manager.py
"""

from autotimm import (
    TransformConfig,
    compare_backends,
    list_transform_presets,
    recommend_backend,
)


def example_classification():
    """Get a recommendation for image classification and configure image_backend."""
    print("=" * 70)
    print("EXAMPLE 1: Image Classification")
    print("=" * 70)

    rec = recommend_backend(task="classification")
    print(rec)
    print()

    # Convert recommendation to TransformConfig with explicit image_backend
    config = rec.to_config(image_size=224, image_backend="auto")
    print(
        f"Created config: backend={config.backend}, preset={config.preset}, "
        f"image_backend={config.image_backend}, image_size={config.image_size}"
    )
    print()


def example_classification_advanced():
    """Advanced Albumentations augmentation for classification with OpenCV decoding."""
    print("=" * 70)
    print("EXAMPLE 2: Classification with Albumentations + image_backend")
    print("=" * 70)

    rec = recommend_backend(task="classification", needs_advanced_augmentation=True)
    print(rec)
    print()

    # Explicit TransformConfig with Albumentations + OpenCV decoding
    albu_config = TransformConfig(
        backend="albumentations",
        preset="strong",
        image_backend="opencv",  # Options: "auto", "pil", "opencv"
        image_size=224,
    )
    print(f"Albumentations config: {albu_config.to_dict()}")
    print(
        f"Available albumentations presets: "
        f"{list_transform_presets(backend='albumentations')}"
    )
    print()


def example_object_detection():
    """Get recommendation for object detection with rectangular image_size."""
    print("=" * 70)
    print("EXAMPLE 3: Object Detection (Rectangular image_size)")
    print("=" * 70)

    rec = recommend_backend(task="detection")
    print(rec)
    print()

    # image_size accepts int (640) or rectangular (height, width) tuple
    config = rec.to_config(
        image_size=(384, 512),
        image_backend="opencv",
        min_bbox_area=10,
    )
    print(
        f"Config created - backend={config.backend}, preset={config.preset}, "
        f"image_size={config.image_size}, image_backend={config.image_backend}"
    )
    print()


def example_segmentation():
    """Get recommendation for semantic segmentation."""
    print("=" * 70)
    print("EXAMPLE 4: Semantic Segmentation")
    print("=" * 70)

    rec = recommend_backend(task="segmentation", needs_spatial_transforms=True)
    print(rec)
    print()

    config = rec.to_config(image_size=(384, 512), image_backend="pil")
    print(
        f"Segmentation config: backend={config.backend}, preset={config.preset}, "
        f"image_backend={config.image_backend}"
    )
    print()


def example_speed_priority():
    """Prioritize transform speed."""
    print("=" * 70)
    print("EXAMPLE 5: Prioritize Speed")
    print("=" * 70)

    rec = recommend_backend(prioritize_speed=True)
    print(rec)
    print()


def example_compare_backends():
    """Compare torchvision and Albumentations backends side by side."""
    print("=" * 70)
    print("EXAMPLE 6: Backend Comparison")
    print("=" * 70)
    print()

    comparison = compare_backends(verbose=True)

    print("\nProgrammatic access:")
    print(f"Torchvision presets: {comparison['torchvision']['presets']}")
    print(f"Albumentations presets: {comparison['albumentations']['presets']}")


def example_summary_across_tasks():
    """Inspect recommended backend and preset across all vision tasks."""
    print("\n" + "=" * 70)
    print("EXAMPLE 7: Recommendations Across Tasks")
    print("=" * 70)

    tasks = ["classification", "detection", "segmentation", "instance_segmentation"]
    for task in tasks:
        rec = recommend_backend(task=task)
        print(f"\nTask: {task}")
        print(f"  Backend: {rec.backend} | Preset: {rec.preset}")
        print(f"  Reasoning: {rec.reasoning}")


if __name__ == "__main__":
    example_classification()
    example_classification_advanced()
    example_object_detection()
    example_segmentation()
    example_speed_priority()
    example_compare_backends()
    example_summary_across_tasks()

    print("\n" + "=" * 70)
    print("All preset manager examples completed!")
    print("=" * 70)
