"""Detection-specific interpretation adapters."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import patches
from PIL import Image
from torch import nn

from autotimm.interpretation._image_utils import (
    to_display_rgb_uint8,
    to_rgb_pil,
    to_rgb_uint8_numpy,
)


class _DetectionGradWrapper(nn.Module):
    """Wrap detection models so GradCAM gets a differentiable (1, C) score tensor."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self._min_num_classes = 1
        if hasattr(model, "hparams"):
            self.hparams = model.hparams

    def preprocess(self, image):
        if hasattr(self.model, "preprocess"):
            return self.model.preprocess(image)
        raise AttributeError("Wrapped model has no preprocess method")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(x)

        # AutoTimm ObjectDetector / YOLOXDetector / InstanceSegmentor:
        # forward() returns (cls_outputs, reg_outputs[, centerness_outputs])
        # where cls_outputs is a list of (B, C, H_l, W_l) tensors.
        if (
            isinstance(out, tuple)
            and len(out) >= 2
            and isinstance(out[0], (list, tuple))
            and len(out[0]) > 0
            and isinstance(out[0][0], torch.Tensor)
            and out[0][0].ndim == 4
        ):
            cls_outputs = out[0]
            return sum(lvl.sum(dim=(2, 3)) for lvl in cls_outputs)

        # Dict detector output
        if isinstance(out, dict):
            if "logits" in out and isinstance(out["logits"], torch.Tensor):
                return out["logits"]
            if "output" in out and isinstance(out["output"], torch.Tensor):
                return out["output"]
            scores = out.get("scores", out.get("confidence"))
            labels = out.get("labels", out.get("class_id"))
            if isinstance(scores, torch.Tensor) and isinstance(labels, torch.Tensor):
                if scores.ndim == 2:
                    scores = scores[0]
                if labels.ndim == 2:
                    labels = labels[0]
                labels_long = labels.long().clamp(min=0)
                max_cls = (
                    int(labels_long.max().item()) + 1
                    if labels_long.numel() > 0
                    else 1
                )
                n_cls = max(max_cls, self._min_num_classes)
                class_scores = torch.zeros(
                    (1, n_cls), device=scores.device, dtype=scores.dtype
                )
                if scores.numel() > 0:
                    class_scores[0].scatter_add_(0, labels_long, scores)
                return class_scores

        # List of dict outputs (e.g. torchvision detectors)
        if isinstance(out, list) and len(out) > 0 and isinstance(out[0], dict):
            first = out[0]
            scores = first.get("scores", first.get("confidence"))
            labels = first.get("labels", first.get("class_id"))
            if isinstance(scores, torch.Tensor) and isinstance(labels, torch.Tensor):
                labels_long = labels.long().clamp(min=0)
                max_cls = (
                    int(labels_long.max().item()) + 1
                    if labels_long.numel() > 0
                    else 1
                )
                n_cls = max(max_cls, self._min_num_classes)
                class_scores = torch.zeros(
                    (1, n_cls), device=scores.device, dtype=scores.dtype
                )
                if scores.numel() > 0:
                    class_scores[0].scatter_add_(0, labels_long, scores)
                return class_scores

        # Tensor detection output: (N, 6) or (1, N, 6) -> [x1, y1, x2, y2, conf, class]
        if isinstance(out, torch.Tensor):
            if (out.ndim == 2 and out.shape[-1] == 6) or (
                out.ndim == 3 and out.shape[-1] == 6
            ):
                dets = out[0] if out.ndim == 3 else out
                scores = dets[:, 4]
                labels_long = dets[:, 5].long().clamp(min=0)
                max_cls = (
                    int(labels_long.max().item()) + 1
                    if labels_long.numel() > 0
                    else 1
                )
                n_cls = max(max_cls, self._min_num_classes)
                class_scores = torch.zeros(
                    (1, n_cls), device=dets.device, dtype=dets.dtype
                )
                if scores.numel() > 0:
                    class_scores[0].scatter_add_(0, labels_long, scores)
                return class_scores
            return out

        return out


def _resolve_detection_target_layer(
    model: nn.Module,
    target_layer: str | nn.Module | None,
) -> nn.Module | None:
    """Resolve target layer on the original model before wrapping.

    For multi-head detection models with a ``backbone`` (such as ObjectDetector,
    YOLOXDetector, and InstanceSegmentor), auto-detecting the last Conv2d inside
    ``model.backbone`` ensures gradients from classification scores always reach
    the hooked layer (avoiding unused mask/regression/centerness branches).
    """
    if isinstance(target_layer, nn.Module):
        return target_layer
    if isinstance(target_layer, str):
        module = model
        for part in target_layer.split("."):
            module = getattr(module, part)
        return module

    backbone = getattr(model, "backbone", None)
    if isinstance(backbone, nn.Module):
        last_conv = None
        for mod in backbone.modules():
            if isinstance(mod, nn.Conv2d):
                last_conv = mod
        if last_conv is not None:
            return last_conv

    return None


def _prepare_detection_image(
    image: str | Path | Image.Image | np.ndarray | torch.Tensor,
) -> tuple[Image.Image | torch.Tensor, np.ndarray]:
    """Convert input image to (explainer_input, uint8 RGB display array)."""
    if isinstance(image, torch.Tensor):
        # Keep detached tensor untouched for model/explainer so normalized
        # floats are never corrupted by uint8 conversion + re-normalization.
        explainer_input = image.detach().clone()
        return explainer_input, to_display_rgb_uint8(explainer_input)

    image_pil = to_rgb_pil(image)
    return image_pil, to_rgb_uint8_numpy(image_pil)


def explain_detection(
    model: torch.nn.Module,
    image: str | Image.Image | np.ndarray | torch.Tensor,
    method: str = "gradcam",
    detection_threshold: float = 0.5,
    bbox: tuple[int, int, int, int] | None = None,
    target_layer: str | torch.nn.Module | None = None,
    colormap: str = "viridis",
    alpha: float = 0.4,
    save_path: str | None = None,
) -> dict:
    """
    Explain object detection predictions.

    This function generates explanations for object detection models by
    creating heatmaps that show which image regions contributed to each
    detected object.

    Args:
        model: Object detection model
        image: Input image
        method: Interpretation method ('gradcam', 'gradcam++')
        detection_threshold: Confidence threshold for detections
        bbox: Specific bbox to explain (x1, y1, x2, y2). If None, explains all detections
        target_layer: Layer to use for GradCAM (None = auto-detect)
        colormap: Matplotlib colormap name
        alpha: Overlay transparency
        save_path: Optional path to save visualization

    Returns:
        Dictionary with:
            - 'detections': List of detection dicts
            - 'heatmaps': List of heatmaps for each detection
            - 'visualization': Combined visualization if save_path provided

    Example:
        >>> from autotimm import ObjectDetector
        >>> from autotimm.interpretation.adapters import explain_detection
        >>> model = ObjectDetector(backbone="resnet50", num_classes=80)
        >>> results = explain_detection(
        ...     model, "image.jpg", detection_threshold=0.5, save_path="detections.png"
        ... )
        >>> print(f"Found {len(results['detections'])} detections")
    """
    explainer_input, image_np = _prepare_detection_image(image)

    resolved_layer = _resolve_detection_target_layer(model, target_layer)
    wrapped_model = _DetectionGradWrapper(model)

    # Create explainer
    if method.lower() == "gradcam":
        from autotimm.interpretation import GradCAM

        explainer = GradCAM(wrapped_model, target_layer=resolved_layer)
    elif method.lower() in ["gradcam++", "gradcampp"]:
        from autotimm.interpretation import GradCAMPlusPlus

        explainer = GradCAMPlusPlus(wrapped_model, target_layer=resolved_layer)
    else:
        raise ValueError(f"Unknown method: {method}")

    # Get detections
    model.eval()
    with torch.inference_mode():
        input_tensor = explainer._preprocess_image(explainer_input)
        if hasattr(model, "predict") and callable(model.predict):
            detections_output = model.predict(input_tensor)
        else:
            detections_output = model(input_tensor)

    # Parse detections (format depends on model type)
    detections = _parse_detections(detections_output, detection_threshold)

    # If specific bbox provided, filter to closest detection
    if bbox is not None:
        closest = _find_closest_detection(detections, bbox)
        detections = [closest] if closest is not None else []

    # Generate heatmaps for each detection
    results = {
        "detections": [],
        "heatmaps": [],
    }

    for detection in detections:
        # Get class ID
        class_id = int(detection["class_id"])
        wrapped_model._min_num_classes = max(
            wrapped_model._min_num_classes, class_id + 1
        )

        # Generate heatmap for this class
        heatmap = explainer.explain(explainer_input, target_class=class_id)

        # Optionally mask heatmap to bbox region
        heatmap_masked = _mask_heatmap_to_bbox(
            heatmap, detection["bbox"], image_np.shape[:2]
        )

        results["detections"].append(
            {
                "bbox": detection["bbox"],
                "class_id": class_id,
                "confidence": detection["confidence"],
                "class_name": detection.get("class_name", f"class_{class_id}"),
            }
        )
        results["heatmaps"].append(heatmap_masked)

    # Create visualization if save path provided
    if save_path:
        viz = _visualize_detection_explanations(
            image_np,
            results["detections"],
            results["heatmaps"],
            colormap=colormap,
            alpha=alpha,
        )
        Image.fromarray(viz).save(save_path)
        results["visualization"] = viz

    return results


def _parse_detections(
    detections_output: torch.Tensor | dict | list | tuple,
    threshold: float,
) -> list[dict]:
    """Parse detection output to standard format."""
    parsed = []

    # Handle list / tuple outputs (e.g. ObjectDetector.predict(), YOLOXDetector.predict(),
    # InstanceSegmentor.predict(), torchvision detectors)
    if isinstance(detections_output, (list, tuple)):
        if len(detections_output) == 0:
            return parsed
        if isinstance(detections_output[0], dict):
            return _parse_detections(detections_output[0], threshold)
        if (
            isinstance(detections_output[0], torch.Tensor)
            and detections_output[0].ndim in (2, 3)
            and detections_output[0].shape[-1] >= 6
        ):
            return _parse_detections(detections_output[0], threshold)
        return parsed

    # Handle dict output (unbatched or batched with leading batch dim 1)
    if isinstance(detections_output, dict):
        boxes = detections_output.get("boxes", detections_output.get("bbox", None))
        scores = detections_output.get(
            "scores", detections_output.get("confidence", None)
        )
        labels = detections_output.get(
            "labels", detections_output.get("class_id", None)
        )

        if boxes is not None and scores is not None and labels is not None:
            boxes = (
                boxes.detach().cpu().numpy()
                if isinstance(boxes, torch.Tensor)
                else np.asarray(boxes)
            )
            scores = (
                scores.detach().cpu().numpy()
                if isinstance(scores, torch.Tensor)
                else np.asarray(scores)
            )
            labels = (
                labels.detach().cpu().numpy()
                if isinstance(labels, torch.Tensor)
                else np.asarray(labels)
            )

            if boxes.ndim == 3:
                boxes = boxes[0]
            if scores.ndim == 2:
                scores = scores[0]
            if labels.ndim == 2:
                labels = labels[0]

            for box, score, label in zip(boxes, scores, labels):
                if float(score) >= threshold:
                    parsed.append(
                        {
                            "bbox": box,
                            "confidence": float(score),
                            "class_id": int(label),
                        }
                    )

    elif isinstance(detections_output, torch.Tensor):
        # Tensor format: (N, 6) or (1, N, 6) with [x1, y1, x2, y2, conf, class]
        dets = detections_output.detach().cpu().numpy()
        if dets.ndim == 3:
            dets = dets[0]  # Remove batch dimension

        for det in dets:
            if len(det) >= 6 and float(det[4]) >= threshold:
                parsed.append(
                    {
                        "bbox": det[:4],
                        "confidence": float(det[4]),
                        "class_id": int(det[5]),
                    }
                )

    return parsed


def _find_closest_detection(
    detections: list[dict],
    target_bbox: tuple[int, int, int, int],
) -> dict:
    """Find detection closest to target bbox."""
    min_dist = float("inf")
    closest = detections[0] if detections else None

    target_center = [
        (target_bbox[0] + target_bbox[2]) / 2,
        (target_bbox[1] + target_bbox[3]) / 2,
    ]

    for det in detections:
        bbox = det["bbox"]
        center = [(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2]
        dist = np.sqrt(
            (center[0] - target_center[0]) ** 2 + (center[1] - target_center[1]) ** 2
        )

        if dist < min_dist:
            min_dist = dist
            closest = det

    return closest


def _mask_heatmap_to_bbox(
    heatmap: np.ndarray,
    bbox: np.ndarray,
    image_shape: tuple[int, int],
) -> np.ndarray:
    """Mask heatmap to bbox region (optional soft masking)."""
    # Resize heatmap to image size
    import cv2

    heatmap_f32 = np.asarray(heatmap, dtype=np.float32)
    heatmap_resized = cv2.resize(heatmap_f32, (image_shape[1], image_shape[0]))

    # Apply Gaussian weighting centered on bbox (x1, y1, x2, y2)
    x1, y1, x2, y2 = [float(coord) for coord in bbox]

    # Create distance-based mask
    y_coords, x_coords = np.ogrid[: image_shape[0], : image_shape[1]]
    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0

    # Gaussian falloff (guard against degenerate zero-area boxes)
    sigma = max(max(x2 - x1, y2 - y1) / 2.0, 1.0)
    distance_sq = (x_coords - center_x) ** 2 + (y_coords - center_y) ** 2
    mask = np.exp(-distance_sq / (2.0 * sigma**2))

    # Apply mask
    heatmap_masked = (heatmap_resized * mask).astype(np.float32)

    # Resize back to original heatmap size
    heatmap_masked = cv2.resize(
        heatmap_masked, (heatmap_f32.shape[1], heatmap_f32.shape[0])
    )

    return heatmap_masked


def _visualize_detection_explanations(
    image: np.ndarray,
    detections: list[dict],
    heatmaps: list[np.ndarray],
    colormap: str = "viridis",
    alpha: float = 0.4,
) -> np.ndarray:
    """Create visualization of detection explanations."""
    from autotimm.interpretation.visualization.heatmap import overlay_heatmap

    # Create figure
    fig, axes = plt.subplots(
        1, min(4, len(detections) + 1), figsize=(4 * min(4, len(detections) + 1), 4)
    )
    if len(detections) == 0 or not isinstance(axes, np.ndarray):
        axes = [axes]

    # Original image with all bboxes
    axes[0].imshow(image)
    axes[0].set_title("Detections", fontsize=12, fontweight="bold")
    axes[0].axis("off")

    for det in detections:
        bbox = det["bbox"]
        rect = patches.Rectangle(
            (bbox[0], bbox[1]),
            bbox[2] - bbox[0],
            bbox[3] - bbox[1],
            linewidth=2,
            edgecolor="red",
            facecolor="none",
        )
        axes[0].add_patch(rect)
        axes[0].text(
            bbox[0],
            bbox[1] - 5,
            f"{det.get('class_name', det['class_id'])}: {det['confidence']:.2f}",
            color="red",
            fontsize=10,
            bbox={"facecolor": "white", "alpha": 0.7},
        )

    # Individual detection explanations
    for idx, (det, heatmap) in enumerate(zip(detections[:3], heatmaps[:3])):
        overlayed = overlay_heatmap(image, heatmap, alpha=alpha, colormap=colormap)
        axes[idx + 1].imshow(overlayed)
        axes[idx + 1].set_title(
            f"Class {det.get('class_name', det['class_id'])} ({det['confidence']:.2f})",
            fontsize=10,
        )
        axes[idx + 1].axis("off")

        # Draw bbox
        bbox = det["bbox"]
        rect = patches.Rectangle(
            (bbox[0], bbox[1]),
            bbox[2] - bbox[0],
            bbox[3] - bbox[1],
            linewidth=2,
            edgecolor="yellow",
            facecolor="none",
        )
        axes[idx + 1].add_patch(rect)

    plt.tight_layout()

    # Convert to numpy array
    fig.canvas.draw()
    viz = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    viz = viz.reshape(fig.canvas.get_width_height()[::-1] + (4,))[:, :, :3]
    plt.close(fig)

    return viz


__all__ = [
    "explain_detection",
]
