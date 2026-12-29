"""Push a trained model checkpoint to Hugging Face Hub.

Reads configuration from the ``HF_PUSH_CFG`` environment variable (JSON)
or from CLI arguments. Strips optimizer state and sensitive paths before
uploading, and generates a model card.

Usage::

    python -m autotimm.flow.push_to_hub --config '{"repo_id": "...", ...}'
    # or via env var (used by NightFlow):
    HF_PUSH_CFG='{"repo_id": "...", ...}' python -m autotimm.flow.push_to_hub
    # or (token read from HF_TOKEN env var to avoid leaking it into shell history):
    HF_TOKEN=hf_... autotimm-flow push-to-hub --repo-id user/model --ckpt-dir /path/to/checkpoints
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from typing import Any

import yaml


class _TupleSafeLoader(yaml.SafeLoader):
    """YAML SafeLoader that safely constructs ``!!python/tuple`` nodes."""


def _construct_python_tuple(loader: yaml.SafeLoader, node: yaml.SequenceNode) -> tuple:
    return tuple(loader.construct_sequence(node))


_TupleSafeLoader.add_constructor(
    "tag:yaml.org,2002:python/tuple", _construct_python_tuple
)

_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:[/\\]")
_MODEL_ID_PREFIXES = ("hf-hub:", "hf_hub:", "timm/")
_MODEL_ID_KEYS = {"backbone", "backbone_name", "model_name"}

_CKPT_SENSITIVE_KEYS = {
    "data_dir",
    "data_directory",
    "project_path",
    "log_dir",
    "default_root_dir",
    "output_dir",
    "root_dir",
    "save_dir",
    "resume_from_checkpoint",
    "ssh_command",
    "ssh_key",
}

_HPARAMS_SENSITIVE_KEYS = _CKPT_SENSITIVE_KEYS | {
    "callbacks",
    "logger",
    "profiler",
}

_TASK_CLASS_BY_TYPE = {
    "classification": "ImageClassifier",
    "image classification": "ImageClassifier",
    "imageclassifier": "ImageClassifier",
    "object detection": "ObjectDetector",
    "detection": "ObjectDetector",
    "objectdetector": "ObjectDetector",
    "yolox": "YOLOXDetector",
    "yolox detection": "YOLOXDetector",
    "yoloxdetector": "YOLOXDetector",
    "semantic segmentation": "SemanticSegmentor",
    "segmentation": "SemanticSegmentor",
    "semanticsegmentor": "SemanticSegmentor",
    "instance segmentation": "InstanceSegmentor",
    "instancesegmentor": "InstanceSegmentor",
}


def _resolve_task_class_name(task_type: Any) -> str:
    """Map a human-readable or class-name *task_type* to an AutoTimm task class."""
    if not isinstance(task_type, str):
        return "ImageClassifier"
    normalized = task_type.strip().lower().replace("_", " ").replace("-", " ")
    return _TASK_CLASS_BY_TYPE.get(normalized, "ImageClassifier")


def _is_local_path(value: str, *, allow_repo_id: bool = False) -> bool:
    """Return True if *value* looks like a local filesystem path.

    Preserves valid Hugging Face Hub / timm identifiers (e.g. ``hf-hub:...``,
    ``hf_hub:...``, ``timm/...``, or ``org/model`` repo IDs that do not look
    like local filesystem paths).
    """
    if not value:
        return False
    if value.startswith(_MODEL_ID_PREFIXES):
        return False
    if value.startswith(("/", "~", "./", "../")):
        return True
    if _WINDOWS_DRIVE_RE.match(value) or "\\" in value:
        return True
    return bool(
        not allow_repo_id
        and ("/" in value or os.sep in value)
        and os.path.exists(value)
    )


def _sanitize_value(
    value: Any, sensitive_keys: set[str], *, key: str | None = None
) -> Any:
    """Recursively sanitize dicts, lists, and tuples."""
    if isinstance(value, dict):
        return _sanitize_hparams(value, sensitive_keys)
    allow_repo_id = key in _MODEL_ID_KEYS
    if isinstance(value, list):
        return [
            _sanitize_value(item, sensitive_keys)
            for item in value
            if not (
                isinstance(item, str)
                and _is_local_path(item, allow_repo_id=allow_repo_id)
            )
        ]
    if isinstance(value, tuple):
        return tuple(
            _sanitize_value(item, sensitive_keys)
            for item in value
            if not (
                isinstance(item, str)
                and _is_local_path(item, allow_repo_id=allow_repo_id)
            )
        )
    return value


def _sanitize_hparams(hp: dict, sensitive_keys: set[str]) -> dict:
    """Recursively remove sensitive keys and local filesystem paths from *hp*."""
    cleaned: dict = {}
    for k, v in hp.items():
        if k in sensitive_keys:
            continue
        allow_repo_id = k in _MODEL_ID_KEYS
        if isinstance(v, str) and _is_local_path(v, allow_repo_id=allow_repo_id):
            continue
        cleaned[k] = _sanitize_value(v, sensitive_keys, key=k)
    return cleaned


def _tuples_to_lists(obj: Any) -> Any:
    """Convert Python tuples to lists so ``yaml.safe_dump`` can serialize them."""
    if isinstance(obj, dict):
        return {k: _tuples_to_lists(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_tuples_to_lists(v) for v in obj]
    return obj


def _select_checkpoint(ckpt_dir: str) -> str | None:
    """Deterministically pick the best checkpoint file in *ckpt_dir*.

    Order of preference:
      1. ``best-*.ckpt`` sorted by modification time descending
      2. ``last.ckpt``
      3. Remaining ``*.ckpt`` sorted by modification time descending
    """
    if not ckpt_dir or not os.path.isdir(ckpt_dir):
        return None

    ckpt_files = [
        f
        for f in os.listdir(ckpt_dir)
        if f.endswith(".ckpt") and os.path.isfile(os.path.join(ckpt_dir, f))
    ]
    if not ckpt_files:
        return None

    def _sort_key(filename: str) -> tuple[float, str]:
        full = os.path.join(ckpt_dir, filename)
        try:
            mtime = os.path.getmtime(full)
        except OSError:
            mtime = 0.0
        return (mtime, filename)

    best_files = [f for f in ckpt_files if f.startswith("best-")]
    if best_files:
        best_files.sort(key=_sort_key, reverse=True)
        return os.path.join(ckpt_dir, best_files[0])

    if "last.ckpt" in ckpt_files:
        return os.path.join(ckpt_dir, "last.ckpt")

    ckpt_files.sort(key=_sort_key, reverse=True)
    return os.path.join(ckpt_dir, ckpt_files[0])


def _normalize_tags(raw_tags: Any) -> list[str]:
    """Normalize tags from a comma-separated string, list of strings, or None."""
    if raw_tags is None:
        return []
    if isinstance(raw_tags, str):
        items = raw_tags.split(",")
    elif isinstance(raw_tags, (list, tuple)):
        items = [str(t) for t in raw_tags]
    else:
        return []
    result: list[str] = []
    for t in items:
        cleaned = t.replace("\r", " ").replace("\n", " ").strip()
        if cleaned:
            result.append(cleaned)
    return result


def _unlink_quietly(path: str | None) -> None:
    if path and os.path.isfile(path):
        try:
            os.unlink(path)
        except OSError:
            pass


def push(cfg: dict) -> dict:
    """Push model to HuggingFace Hub. Returns ``{"success": True, "url": ...}`` or ``{"error": ...}``."""
    if not isinstance(cfg, dict):
        return {"error": "Configuration must be a JSON object."}

    repo_id = cfg.get("repo_id")
    token = cfg.get("token") or os.environ.get("HF_TOKEN")
    ckpt_dir = cfg.get("ckpt_dir")

    missing = [
        name
        for name, val in (
            ("repo_id", repo_id),
            ("token", token),
            ("ckpt_dir", ckpt_dir),
        )
        if not val
    ]
    if missing:
        return {"error": f"Missing required configuration key(s): {', '.join(missing)}"}

    try:
        from huggingface_hub import HfApi, create_repo
    except ImportError:
        return {
            "error": "huggingface_hub is not installed. Run: pip install huggingface_hub"
        }

    hparams_path = cfg.get("hparams_path", "")
    task_type = cfg.get("task_type", "Classification")
    backbone = cfg.get("backbone", "unknown")
    num_classes = cfg.get("num_classes", 10)
    image_size = cfg.get("image_size", 224)
    acc_str = cfg.get("acc_str", "N/A")
    test_acc_str = cfg.get("test_acc_str", "N/A")
    is_private = cfg.get("is_private", False)
    model_name = cfg.get("model_name", f"{backbone} — {task_type}")
    description = cfg.get("description", "")
    raw_license = cfg.get("license")
    license_id = (
        str(raw_license).replace("\r", " ").replace("\n", " ").strip()
        if raw_license is not None
        else ""
    ) or "apache-2.0"
    user_tags = _normalize_tags(cfg.get("tags"))

    # Find checkpoint deterministically
    ckpt_file = _select_checkpoint(ckpt_dir)
    if not ckpt_file:
        return {
            "error": "No checkpoint file found. Training may not have saved a model yet."
        }

    api = HfApi(token=token)

    # Create repo (ok if exists)
    try:
        create_repo(repo_id, token=token, exist_ok=True, private=is_private)
    except Exception as e:
        return {"error": f"Failed to create repository: {e}"}

    # Strip optimizer state and sensitive local paths from checkpoint before upload
    import torch

    from autotimm.core.utils import safe_torch_load

    clean_ckpt: str | None = None
    clean_hparams_path: str | None = None
    readme_path: str | None = None

    try:
        try:
            raw = safe_torch_load(ckpt_file, map_location="cpu")
            if not isinstance(raw, dict):
                raise ValueError(
                    f"Expected checkpoint dictionary, got {type(raw).__name__}"
                )
            keep_keys = {
                "state_dict",
                "hyper_parameters",
                "pytorch-lightning_version",
                "epoch",
                "global_step",
            }
            cleaned = {k: v for k, v in raw.items() if k in keep_keys}
            if isinstance(cleaned.get("hyper_parameters"), dict):
                cleaned["hyper_parameters"] = _sanitize_hparams(
                    cleaned["hyper_parameters"], _CKPT_SENSITIVE_KEYS
                )
            with tempfile.NamedTemporaryFile(suffix=".ckpt", delete=False) as _tmp:
                clean_ckpt = _tmp.name
            torch.save(cleaned, clean_ckpt)
        except Exception as e:
            return {"error": f"Failed to sanitize checkpoint before upload: {e}"}

        # Generate model card with safely serialized YAML frontmatter
        all_tags = list(dict.fromkeys(["autotimm"] + user_tags))
        frontmatter = {
            "library_name": "pytorch",
            "license": license_id,
            "tags": all_tags,
            "datasets": [],
            "metrics": ["accuracy"],
        }
        frontmatter_yaml = yaml.safe_dump(
            frontmatter, sort_keys=False, allow_unicode=True
        ).strip()
        task_cls_name = _resolve_task_class_name(task_type)
        desc_line = f"\n\n{description}\n" if description else "\n"
        model_card = f"""---
{frontmatter_yaml}
---

# {model_name}
{desc_line}
Trained using the **AutoTimm** framework.

## Model Details

| Property | Value |
|----------|-------|
| **Backbone** | {backbone} |
| **Task** | {task_type} |
| **Image Size** | {image_size}x{image_size} |
| **Num Classes** | {num_classes} |
| **Val Accuracy** | {acc_str} |
| **Test Accuracy** | {test_acc_str} |

## Usage

```python
import torch
from PIL import Image
from torchvision import transforms
from autotimm import {task_cls_name}

# Load model
model = {task_cls_name}.load_from_checkpoint("pytorch_model.ckpt")
model.eval()

# Preprocess
transform = transforms.Compose([
    transforms.Resize(({image_size}, {image_size})),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

image = Image.open("image.jpg").convert("RGB")
input_tensor = transform(image).unsqueeze(0)

with torch.no_grad():
    output = model(input_tensor)
```

## Training

Trained with PyTorch Lightning + timm via AutoTimm.
"""

        # Sanitize hparams — strip local paths and sensitive keys before uploading
        if hparams_path and os.path.isfile(hparams_path):
            _htmp_path: str | None = None
            try:
                with open(hparams_path, encoding="utf-8") as f:
                    hp = yaml.load(f, Loader=_TupleSafeLoader) or {}
                if isinstance(hp, dict):
                    hp = _sanitize_hparams(hp, _HPARAMS_SENSITIVE_KEYS)
                    hp_serializable = _tuples_to_lists(hp)
                    with tempfile.NamedTemporaryFile(
                        mode="w",
                        suffix=".yaml",
                        delete=False,
                        encoding="utf-8",
                        newline="\n",
                    ) as _htmp:
                        _htmp_path = _htmp.name
                        yaml.safe_dump(
                            hp_serializable,
                            _htmp,
                            default_flow_style=False,
                            sort_keys=False,
                        )
                    clean_hparams_path = _htmp_path
            except Exception:
                _unlink_quietly(_htmp_path)

        # Upload files
        try:
            api.upload_file(
                path_or_fileobj=clean_ckpt,
                path_in_repo="pytorch_model.ckpt",
                repo_id=repo_id,
                token=token,
            )

            if clean_hparams_path:
                api.upload_file(
                    path_or_fileobj=clean_hparams_path,
                    path_in_repo="hparams.yaml",
                    repo_id=repo_id,
                    token=token,
                )

            with tempfile.NamedTemporaryFile(
                mode="w",
                suffix=".md",
                delete=False,
                encoding="utf-8",
                newline="\n",
            ) as tmp:
                readme_path = tmp.name
                tmp.write(model_card)
            api.upload_file(
                path_or_fileobj=readme_path,
                path_in_repo="README.md",
                repo_id=repo_id,
                token=token,
            )

            url = f"https://huggingface.co/{repo_id}"
            return {"success": True, "url": url}
        except Exception as e:
            return {"error": f"Upload failed: {e}"}
    finally:
        _unlink_quietly(clean_ckpt)
        _unlink_quietly(clean_hparams_path)
        _unlink_quietly(readme_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Push model to Hugging Face Hub")
    parser.add_argument(
        "--config",
        default=None,
        help="JSON config string (alternative to HF_PUSH_CFG env var)",
    )
    parser.add_argument("--repo-id", default=None, help="HuggingFace repo ID")
    parser.add_argument(
        "--token",
        default=None,
        help=(
            "HuggingFace token. Prefer setting the HF_TOKEN env var instead — "
            "a token passed on the command line is visible in shell history "
            "and process listings."
        ),
    )
    parser.add_argument("--ckpt-dir", default=None, help="Checkpoint directory")
    parser.add_argument("--hparams-path", default=None, help="Path to hparams.yaml")
    parser.add_argument("--task-type", default="Classification")
    parser.add_argument("--backbone", default="unknown")
    parser.add_argument("--num-classes", type=int, default=10)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--acc-str", default="N/A")
    parser.add_argument("--test-acc-str", default="N/A")
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--description", default="")
    parser.add_argument("--license", default="apache-2.0")
    parser.add_argument("--tags", default="")
    args = parser.parse_args()

    # Priority: --config flag > HF_PUSH_CFG env var > individual CLI args
    if args.config is not None or "HF_PUSH_CFG" in os.environ:
        raw_json = args.config if args.config is not None else os.environ["HF_PUSH_CFG"]
        try:
            cfg = json.loads(raw_json)
        except json.JSONDecodeError as e:
            print(json.dumps({"error": f"Invalid JSON configuration: {e}"}))
            sys.exit(1)
        if not isinstance(cfg, dict):
            print(json.dumps({"error": "Configuration must be a JSON object."}))
            sys.exit(1)
        if not cfg.get("token") and os.environ.get("HF_TOKEN"):
            cfg["token"] = os.environ["HF_TOKEN"]
        missing = [k for k in ("repo_id", "token", "ckpt_dir") if not cfg.get(k)]
        if missing:
            print(
                json.dumps(
                    {
                        "error": f"Missing required configuration key(s): {', '.join(missing)}"
                    }
                )
            )
            sys.exit(1)
    elif args.repo_id and (args.token or os.environ.get("HF_TOKEN")) and args.ckpt_dir:
        cfg = {
            "repo_id": args.repo_id,
            "token": args.token or os.environ.get("HF_TOKEN"),
            "ckpt_dir": args.ckpt_dir,
            "hparams_path": args.hparams_path or "",
            "task_type": args.task_type,
            "backbone": args.backbone,
            "num_classes": args.num_classes,
            "image_size": args.image_size,
            "acc_str": args.acc_str,
            "test_acc_str": args.test_acc_str,
            "is_private": args.private,
            "model_name": args.model_name or f"{args.backbone} — {args.task_type}",
            "description": args.description,
            "license": args.license,
            "tags": args.tags,
        }
    else:
        print(
            json.dumps(
                {
                    "error": "Provide --config, set HF_PUSH_CFG env var, or pass --repo-id --token --ckpt-dir"
                }
            )
        )
        sys.exit(1)

    result = push(cfg)
    print(json.dumps(result))
    if "error" in result:
        sys.exit(1)


if __name__ == "__main__":
    main()
