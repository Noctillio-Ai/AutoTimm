"""LightningCLI integration for AutoTimm.

Provides a unified command-line interface for training, validation, testing,
prediction, model export, and interpretation using AutoTimm task classes and
data modules.

Usage:
    autotimm fit --config config.yaml
    python -m autotimm fit --config config.yaml
    autotimm fit --config config.yaml --model.lr 0.001 --trainer.max_epochs 20
    autotimm export-onnx --checkpoint model.ckpt --output model.onnx
    autotimm export-jit --checkpoint model.ckpt --output model.pt
    autotimm interpret --checkpoint model.ckpt --image img.jpg --output-dir out/
"""

from __future__ import annotations

import importlib
import sys

import pytorch_lightning as pl
from pytorch_lightning.cli import LightningCLI

# Import data module classes so LightningCLI can discover them as subclasses
from autotimm.data.datamodule import ImageDataModule  # noqa: F401
from autotimm.data.detection_datamodule import DetectionDataModule  # noqa: F401
from autotimm.data.instance_datamodule import (  # noqa: F401
    InstanceSegmentationDataModule,
)
from autotimm.data.multilabel_datamodule import MultiLabelImageDataModule  # noqa: F401
from autotimm.data.segmentation_datamodule import SegmentationDataModule  # noqa: F401

# Import task classes so LightningCLI can discover them as subclasses
from autotimm.tasks.classification import ImageClassifier  # noqa: F401
from autotimm.tasks.instance_segmentation import InstanceSegmentor  # noqa: F401
from autotimm.tasks.object_detection import ObjectDetector  # noqa: F401
from autotimm.tasks.semantic_segmentation import SemanticSegmentor  # noqa: F401
from autotimm.tasks.yolox_detector import YOLOXDetector  # noqa: F401
from autotimm.training.trainer import AutoTrainer

_SUBCOMMAND_DISPATCH: dict[str, tuple[str, str]] = {
    "export-onnx": ("autotimm.export.export_onnx", "main"),
    "export-jit": ("autotimm.export.export_jit", "main"),
    "interpret": ("autotimm.cli.interpret_cli", "main"),
}


class AutoTimmCLI(LightningCLI):
    """AutoTimm command-line interface built on LightningCLI.

    Supports subcommands: ``fit``, ``validate``, ``test``, ``predict`` (via
    LightningCLI), as well as ``export-onnx``, ``export-jit``, and
    ``interpret`` (dispatched by :func:`main`).
    Uses ``AutoTrainer`` as the default trainer class and discovers all
    AutoTimm task and data module classes automatically.

    Example:
        >>> # From the command line:
        >>> # autotimm fit --config config.yaml
        >>> # autotimm fit --config config.yaml --trainer.max_epochs 20
        >>> # autotimm export-onnx --checkpoint model.ckpt --output model.onnx
    """


def main(args: list[str] | None = None) -> None:
    """Entry point for the unified AutoTimm CLI.

    Dispatches ``export-onnx``, ``export-jit``, and ``interpret`` to their
    dedicated subcommand entry points, and delegates all other invocations
    (``fit``, ``validate``, ``test``, ``predict``, ``--help``, etc.) to
    :class:`AutoTimmCLI`.
    """
    if args is None:
        prog = sys.argv[0] if sys.argv else "autotimm"
        argv_tail = sys.argv[1:]
    else:
        prog = "autotimm"
        argv_tail = list(args)

    subcommand = argv_tail[0] if argv_tail else None
    if subcommand in _SUBCOMMAND_DISPATCH:
        module_name, fn_name = _SUBCOMMAND_DISPATCH[subcommand]
        target_mod = importlib.import_module(module_name)
        target_main = getattr(target_mod, fn_name)

        original_argv = sys.argv
        try:
            sys.argv = [f"{prog} {subcommand}", *argv_tail[1:]]
            target_main()
        finally:
            sys.argv = original_argv
        return

    cli_kwargs: dict = {
        "model_class": pl.LightningModule,
        "datamodule_class": pl.LightningDataModule,
        "trainer_class": AutoTrainer,
        "subclass_mode_model": True,
        "subclass_mode_data": True,
        "save_config_callback": None,
        "seed_everything_default": False,
    }
    if args is not None:
        cli_kwargs["args"] = args
    AutoTimmCLI(**cli_kwargs)


if __name__ == "__main__":
    main()
