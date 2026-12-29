"""Shared checkpoint/hparams resolution helpers for the export CLIs.

Both :mod:`autotimm.export.export_jit` and :mod:`autotimm.export.export_onnx`
need to resolve a task class, read hparams from a YAML sidecar file (or fall
back to peeking into the checkpoint), and determine the model's input size
before tracing. That logic is identical between the two CLIs, so it lives
here once.
"""

from __future__ import annotations

import os
from typing import Any

import yaml  # PyYAML — bundled with PyTorch Lightning

from autotimm.core.utils import safe_torch_load


class _TupleSafeLoader(yaml.SafeLoader):
    """YAML SafeLoader that safely constructs ``!!python/tuple`` nodes."""


def _construct_python_tuple(loader: yaml.SafeLoader, node: yaml.SequenceNode) -> tuple:
    return tuple(loader.construct_sequence(node))


_TupleSafeLoader.add_constructor(
    "tag:yaml.org,2002:python/tuple", _construct_python_tuple
)


TASK_CLASS_MAP = {
    "ImageClassifier": "autotimm.tasks.classification.ImageClassifier",
    "ObjectDetector": "autotimm.tasks.object_detection.ObjectDetector",
    "SemanticSegmentor": "autotimm.tasks.semantic_segmentation.SemanticSegmentor",
    "InstanceSegmentor": "autotimm.tasks.instance_segmentation.InstanceSegmentor",
    "YOLOXDetector": "autotimm.tasks.yolox_detector.YOLOXDetector",
}


def resolve_task_class(name: str):
    """Import and return the task class by name."""
    dotted = TASK_CLASS_MAP.get(name)
    if dotted is None:
        raise ValueError(f"Unknown task class: {name}. Valid: {list(TASK_CLASS_MAP)}")
    module_path, cls_name = dotted.rsplit(".", 1)
    import importlib

    mod = importlib.import_module(module_path)
    return getattr(mod, cls_name)


def _unwrap_hparams(hp: Any) -> dict:
    """Unwrap LightningCLI ``init_args`` nesting while preserving top-level seed."""
    if not isinstance(hp, dict):
        return {}
    init_args = hp.get("init_args")
    if isinstance(init_args, dict):
        unwrapped = dict(init_args)
        for key in ("seed_everything", "seed"):
            if key in hp and key not in unwrapped:
                unwrapped[key] = hp[key]
        return unwrapped
    return hp


def parse_hparams_yaml(path: str) -> dict:
    """Read an hparams.yaml file safely (supporting ``!!python/tuple``)."""
    with open(path) as f:
        data = yaml.load(f, Loader=_TupleSafeLoader) or {}
    return data if isinstance(data, dict) else {}


def build_load_overrides(hp: dict) -> dict:
    """Build ``load_from_checkpoint`` overrides from an hparams dict."""
    hp = _unwrap_hparams(hp)
    override: dict = {}
    backbone = hp.get("backbone") or hp.get("backbone_name")
    if backbone is not None:
        override["backbone"] = backbone
    model_name = hp.get("model_name")
    if model_name is not None:
        override["model_name"] = model_name
    num_classes = hp.get("num_classes")
    if num_classes is not None:
        override["num_classes"] = int(num_classes)
    override["compile_model"] = False
    return override


def get_hparams(hparams_yaml: str | None, checkpoint_path: str) -> dict:
    """Load hparams from YAML file, falling back to checkpoint peek."""
    if hparams_yaml and os.path.isfile(hparams_yaml):
        return _unwrap_hparams(parse_hparams_yaml(hparams_yaml))
    # Fallback: peek into checkpoint
    ckpt = safe_torch_load(checkpoint_path, map_location="cpu")
    hp = ckpt.get("hyper_parameters", {})
    return _unwrap_hparams(hp)


def resolve_input_size(
    checkpoint_path: str | None = None,
    task_class=None,
    default_size: int = 224,
    hparams_yaml: str | None = None,
    *,
    hp: dict | None = None,
    explicit_size: int | None = None,
) -> int:
    """Determine image input size from CLI arg, hparams, or *default_size*.

    Reads ``image_size`` directly from *hp* / *hparams_yaml* / checkpoint
    ``hyper_parameters`` without instantiating or loading the model a second
    time. When *explicit_size* is provided (not ``None``), it always takes
    precedence over hparams.
    """
    if explicit_size is not None:
        return int(explicit_size)

    if hp is None:
        if checkpoint_path is not None:
            hp = get_hparams(hparams_yaml, checkpoint_path)
        elif hparams_yaml and os.path.isfile(hparams_yaml):
            hp = _unwrap_hparams(parse_hparams_yaml(hparams_yaml))
        else:
            hp = {}
    else:
        hp = _unwrap_hparams(hp)

    img_size = hp.get("image_size")
    if img_size is not None:
        if isinstance(img_size, (tuple, list)) and len(img_size) > 0:
            return int(img_size[0])
        if isinstance(img_size, (int, float)):
            return int(img_size)
    return default_size
