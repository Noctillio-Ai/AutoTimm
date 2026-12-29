"""Standalone CLI for running model interpretation.

Invoked as: python -m autotimm.cli.interpret_cli --checkpoint <path> --image <path> ...

Outputs JSON to stdout with heatmap file paths and predicted class.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch
import torchvision.transforms as T
from PIL import Image

from autotimm.export._export_cli_common import (
    TASK_CLASS_MAP,  # noqa: F401
    _unwrap_hparams,  # noqa: F401
)
from autotimm.export._export_cli_common import (
    build_load_overrides as _build_overrides_from_hparams,
)
from autotimm.export._export_cli_common import (
    get_hparams as _get_hparams,
)
from autotimm.export._export_cli_common import (
    parse_hparams_yaml as _parse_hparams_yaml,  # noqa: F401
)
from autotimm.export._export_cli_common import (
    resolve_task_class as _resolve_task_class,
)

DETECTION_TASK_CLASSES = {"ObjectDetector", "YOLOXDetector", "InstanceSegmentor"}
SEGMENTATION_TASK_CLASSES = {"SemanticSegmentor"}

METHOD_MAP = {
    "gradcam": "GradCAM",
    "gradcampp": "GradCAMPlusPlus",
    "integrated_gradients": "IntegratedGradients",
    "smoothgrad": "SmoothGrad",
    "attention_rollout": "AttentionRollout",
    "attention_flow": "AttentionFlow",
}

ATTENTION_METHODS = {"attention_rollout", "attention_flow"}


def _load_model(checkpoint: str, task_class_name: str, hparams_yaml: str | None = None):
    """Load a model from checkpoint.

    Args:
        checkpoint: Path to the ``.ckpt`` file.
        task_class_name: Name of the task class (e.g. ``ImageClassifier``).
        hparams_yaml: Optional path to ``hparams.yaml`` saved by the logger
            in ``logs/<run_id>/``.  When provided, backbone and other required
            constructor args are read from this file.
    """
    from pytorch_lightning import seed_everything

    cls = _resolve_task_class(task_class_name)
    hp = _get_hparams(hparams_yaml, checkpoint)

    # Use the seed from hparams (matches training), default to 42
    seed = hp.get("seed_everything", hp.get("seed", 42))
    if seed is None:
        seed = 42

    seed_everything(seed)

    override = _build_overrides_from_hparams(hp)
    model = cls.load_from_checkpoint(checkpoint, map_location="cpu", **override)
    model.eval()
    return model


def _is_vit(model) -> bool:
    """Heuristic check if model uses a Vision Transformer backbone."""
    # Check model name stored in hparams
    backbone_name = ""
    if hasattr(model, "hparams"):
        backbone_name = str(getattr(model.hparams, "backbone", "")).lower()
    # Check for common ViT indicators
    vit_keywords = ["vit", "deit", "beit", "swin", "eva", "maxvit"]
    if any(kw in backbone_name for kw in vit_keywords):
        return True
    # Check for transformer blocks in the model
    for name, _ in model.named_modules():
        if "attn" in name.lower() and "self_attn" not in name.lower():
            return True
    return False


def _get_task_type(model, task_class: str | None = None) -> str:
    """Return ``'detection'``, ``'segmentation'``, or ``'classification'``."""
    if task_class in DETECTION_TASK_CLASSES:
        return "detection"
    if task_class in SEGMENTATION_TASK_CLASSES:
        return "segmentation"
    mro_names = {c.__name__ for c in type(model).__mro__}
    if mro_names & DETECTION_TASK_CLASSES:
        return "detection"
    if mro_names & SEGMENTATION_TASK_CLASSES:
        return "segmentation"
    return "classification"


def _preprocess_image_for_inference(model, image: Image.Image) -> torch.Tensor:
    """Preprocess a PIL image into a batched tensor on the model's device.

    Avoids instantiating ``GradCAM`` (which requires a ``Conv2d`` layer and
    registers hooks).
    """
    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")

    if hasattr(model, "preprocess"):
        try:
            tensor = model.preprocess(image)
            if isinstance(tensor, torch.Tensor):
                if tensor.ndim == 3:
                    tensor = tensor.unsqueeze(0)
                return tensor.to(device)
        except Exception:
            pass

    try:
        from autotimm.data.timm_transforms import resolve_backbone_data_config

        backbone_name = ""
        if hasattr(model, "hparams"):
            backbone_name = str(
                getattr(model.hparams, "backbone", "")
                or getattr(model.hparams, "backbone_name", "")
            )
        if backbone_name:
            cfg = resolve_backbone_data_config(backbone_name)
            mean = cfg.get("mean", (0.485, 0.456, 0.406))
            std = cfg.get("std", (0.229, 0.224, 0.225))
            input_size = cfg.get("input_size", (3, 224, 224))
            crop_pct = cfg.get("crop_pct", 0.875)
            img_size = input_size[-1]
            resize_size = int(img_size / crop_pct)
            transform = T.Compose(
                [
                    T.Resize(resize_size, interpolation=T.InterpolationMode.BICUBIC),
                    T.CenterCrop(img_size),
                    T.ToTensor(),
                    T.Normalize(mean=mean, std=std),
                ]
            )
            return transform(image).unsqueeze(0).to(device)
    except Exception:
        pass

    transform = T.Compose(
        [
            T.Resize(256, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    return transform(image).unsqueeze(0).to(device)


def _run_method(
    model,
    image: Image.Image,
    method_id: str,
    output_dir: str,
    task_class: str | None = None,
):
    """Run a single interpretation method and save the result."""
    import matplotlib

    matplotlib.use("Agg")

    if method_id not in METHOD_MAP:
        return None, f"Unknown method: {method_id}"

    task_type = _get_task_type(model, task_class=task_class)
    out_path = os.path.join(output_dir, f"{method_id}.png")

    if task_type == "detection":
        if method_id not in {"gradcam", "gradcampp"}:
            return (
                None,
                (
                    f"Method '{method_id}' is not supported for detection/instance tasks "
                    "(supported: gradcam, gradcampp)"
                ),
            )
        from autotimm.interpretation import explain_detection

        explain_detection(
            model,
            image,
            method=method_id,
            colormap="jet",
            alpha=0.4,
            save_path=out_path,
        )
        return out_path, None

    if task_type == "segmentation":
        if method_id not in {"gradcam", "gradcampp"}:
            return (
                None,
                (
                    f"Method '{method_id}' is not supported for semantic segmentation "
                    "(supported: gradcam, gradcampp)"
                ),
            )
        from autotimm.interpretation import explain_segmentation

        explain_segmentation(
            model,
            image,
            method=method_id,
            colormap="jet",
            alpha=0.4,
            save_path=out_path,
        )
        return out_path, None

    from autotimm.interpretation import (
        AttentionFlow,
        AttentionRollout,
        GradCAM,
        GradCAMPlusPlus,
        IntegratedGradients,
        SmoothGrad,
    )
    from autotimm.interpretation.visualization.heatmap import (
        save_heatmap,
    )

    constructors = {
        "gradcam": lambda m: GradCAM(m),
        "gradcampp": lambda m: GradCAMPlusPlus(m),
        "integrated_gradients": lambda m: IntegratedGradients(m),
        "smoothgrad": lambda m: SmoothGrad(GradCAM(m)),
        "attention_rollout": lambda m: AttentionRollout(m),
        "attention_flow": lambda m: AttentionFlow(m),
    }

    # Check if this is an attention method on a non-ViT model
    if method_id in ATTENTION_METHODS and not _is_vit(model):
        return (
            None,
            f"Not a Vision Transformer model — {METHOD_MAP[method_id]} requires attention layers",
        )

    explainer = constructors[method_id](model)
    try:
        heatmap = explainer.explain(image)
    finally:
        if hasattr(explainer, "_remove_hooks"):
            explainer._remove_hooks()
        inner = getattr(explainer, "interpreter", None)
        if inner is not None and hasattr(inner, "_remove_hooks"):
            inner._remove_hooks()

    # Save as overlay only (no side-by-side original)
    save_heatmap(
        image,
        heatmap,
        out_path,
        colormap="jet",
        alpha=0.4,
        show_original=False,
    )

    return out_path, None


def _get_predicted_class(
    model,
    image: Image.Image,
    task_class: str | None = None,
) -> int | None:
    """Run forward pass to get predicted class index without registering hooks."""
    model.eval()
    input_tensor = _preprocess_image_for_inference(model, image)
    task_type = _get_task_type(model, task_class=task_class)

    with torch.inference_mode():
        if task_type == "detection" and hasattr(model, "predict"):
            preds = model.predict(input_tensor)
            if isinstance(preds, list) and preds and isinstance(preds[0], dict):
                labels = preds[0].get("labels")
                scores = preds[0].get("scores")
                if (
                    isinstance(labels, torch.Tensor)
                    and labels.numel() > 0
                    and isinstance(scores, torch.Tensor)
                    and scores.numel() > 0
                ):
                    top_idx = int(scores.argmax().item())
                    return int(labels[top_idx].item())
            return None

        output = model(input_tensor)
        if isinstance(output, dict):
            output = output.get(
                "logits", output.get("output", next(iter(output.values())))
            )

        if not isinstance(output, torch.Tensor):
            return None

        if output.ndim == 2:
            # Classification logits: [B, C]
            return int(output.argmax(dim=1).item())
        if output.ndim == 4:
            # Semantic segmentation logits: [B, C, H, W] -> dominant class
            pred_mask = output.argmax(dim=1)
            unique, counts = torch.unique(pred_mask, return_counts=True)
            sorted_idx = torch.argsort(counts, descending=True)
            for idx in sorted_idx:
                cls_id = int(unique[idx].item())
                if cls_id != 0:
                    return cls_id
            return int(unique[sorted_idx[0]].item())
        if output.ndim == 1:
            return int(output.argmax(dim=0).item())
        return None


def main():
    parser = argparse.ArgumentParser(description="Run model interpretation methods")
    parser.add_argument("--checkpoint", required=True, help="Path to .ckpt file")
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument(
        "--methods",
        default="gradcam,gradcampp,integrated_gradients,smoothgrad,attention_rollout,attention_flow",
        help="Comma-separated list of methods",
    )
    parser.add_argument("--output-dir", required=True, help="Directory for output PNGs")
    parser.add_argument(
        "--task-class",
        default="ImageClassifier",
        help="Task class name (default: ImageClassifier)",
    )
    parser.add_argument(
        "--hparams-yaml",
        default=None,
        help="Path to hparams.yaml (logs/<run_id>/hparams.yaml)",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    try:
        model = _load_model(args.checkpoint, args.task_class, args.hparams_yaml)
        image = Image.open(args.image).convert("RGB")

        methods = [m.strip() for m in args.methods.split(",") if m.strip()]

        results = {}
        errors = {}

        # Get predicted class
        predicted_class = _get_predicted_class(model, image, task_class=args.task_class)

        for method_id in methods:
            try:
                path, err = _run_method(
                    model,
                    image,
                    method_id,
                    args.output_dir,
                    task_class=args.task_class,
                )
                if err:
                    errors[method_id] = err
                else:
                    results[method_id] = path
            except Exception as e:
                errors[method_id] = str(e)

        output = {
            "results": results,
            "predicted_class": predicted_class,
            "errors": errors,
        }

        print(json.dumps(output))
    except Exception as e:
        print(json.dumps({"error": str(e), "results": {}, "errors": {}}))
        sys.exit(1)


if __name__ == "__main__":
    main()
