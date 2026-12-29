"""Tests for Core, Trainer, CLI, Export, and Packaging QoL improvements."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import pytorch_lightning as pl
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import autotimm as at
from autotimm.cli import _cli, interpret_cli
from autotimm.core import (
    tensor_to_numpy_image,
    to_rgb_pil,
    to_rgb_uint8_numpy,
)
from autotimm.core import image_utils
from autotimm.data.transform_config import TransformConfig
from autotimm.export import (
    export_to_onnx,
    export_to_torchscript,
    load_export_metadata,
    load_onnx,
    load_torchscript,
)
from autotimm.export import _export_cli_common
from autotimm.export._export import _extract_export_metadata
from autotimm.training import AutoTrainer, validate_compatibility

try:
    import onnx
    import onnxruntime as ort  # noqa: F401

    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False


# ===========================================================================
# 1. Shared image_utils helpers
# ===========================================================================


class TestImageUtils:
    """Tests for autotimm.core.image_utils helpers."""

    def test_exports_from_core(self):
        assert to_rgb_pil is image_utils.to_rgb_pil
        assert to_rgb_uint8_numpy is image_utils.to_rgb_uint8_numpy
        assert tensor_to_numpy_image is image_utils.tensor_to_numpy_image

    def test_to_rgb_uint8_numpy_from_pil_modes(self):
        rgb = Image.new("RGB", (16, 12), color=(10, 20, 30))
        arr = to_rgb_uint8_numpy(rgb)
        assert arr.shape == (12, 16, 3)
        assert arr.dtype == np.uint8
        assert arr.flags["C_CONTIGUOUS"]
        assert tuple(arr[0, 0]) == (10, 20, 30)

        gray = Image.new("L", (16, 12), color=128)
        arr_g = to_rgb_uint8_numpy(gray)
        assert arr_g.shape == (12, 16, 3)
        assert tuple(arr_g[0, 0]) == (128, 128, 128)

        rgba = Image.new("RGBA", (16, 12), color=(50, 100, 150, 200))
        arr_a = to_rgb_uint8_numpy(rgba)
        assert arr_a.shape == (12, 16, 3)
        assert tuple(arr_a[0, 0]) == (50, 100, 150)

        palette = rgb.convert("P")
        arr_p = to_rgb_uint8_numpy(palette)
        assert arr_p.shape == (12, 16, 3)
        assert arr_p.dtype == np.uint8

    def test_to_rgb_uint8_numpy_and_pil_from_path(self, tmp_path):
        img_path = tmp_path / "sample.png"
        Image.new("RGBA", (10, 8), color=(12, 34, 56, 255)).save(img_path)

        arr_path = to_rgb_uint8_numpy(img_path)
        arr_str = to_rgb_uint8_numpy(str(img_path))
        assert arr_path.shape == (8, 10, 3)
        assert arr_path.dtype == np.uint8
        assert np.array_equal(arr_path, arr_str)
        assert tuple(arr_path[0, 0]) == (12, 34, 56)

        pil_img = to_rgb_pil(img_path)
        assert isinstance(pil_img, Image.Image)
        assert pil_img.mode == "RGB"
        assert pil_img.size == (10, 8)

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_to_rgb_uint8_numpy_float_0_1_and_0_255(self, dtype):
        arr_unit = np.full((8, 10, 3), 0.5, dtype=dtype)
        out_unit = to_rgb_uint8_numpy(arr_unit)
        assert out_unit.shape == (8, 10, 3)
        assert out_unit.dtype == np.uint8
        assert out_unit[0, 0, 0] == 128

        arr_255 = np.full((8, 10, 3), 200.0, dtype=dtype)
        out_255 = to_rgb_uint8_numpy(arr_255)
        assert out_255.shape == (8, 10, 3)
        assert out_255.dtype == np.uint8
        assert out_255[0, 0, 0] == 200

    def test_to_rgb_uint8_numpy_grayscale_rgba_chw_and_4d_numpy(self):
        # 2D grayscale
        gray2d = np.full((8, 10), 77, dtype=np.uint8)
        out_2d = to_rgb_uint8_numpy(gray2d)
        assert out_2d.shape == (8, 10, 3)
        assert tuple(out_2d[0, 0]) == (77, 77, 77)

        # 3D single-channel
        gray3d = np.full((8, 10, 1), 99, dtype=np.uint8)
        out_3d = to_rgb_uint8_numpy(gray3d)
        assert out_3d.shape == (8, 10, 3)
        assert tuple(out_3d[0, 0]) == (99, 99, 99)

        # RGBA
        rgba = np.zeros((8, 10, 4), dtype=np.uint8)
        rgba[..., 0] = 10
        rgba[..., 1] = 20
        rgba[..., 2] = 30
        rgba[..., 3] = 255
        out_rgba = to_rgb_uint8_numpy(rgba)
        assert out_rgba.shape == (8, 10, 3)
        assert tuple(out_rgba[0, 0]) == (10, 20, 30)

        # CHW numpy
        chw = np.zeros((3, 8, 10), dtype=np.uint8)
        chw[0] = 5
        chw[1] = 15
        chw[2] = 25
        out_chw = to_rgb_uint8_numpy(chw)
        assert out_chw.shape == (8, 10, 3)
        assert tuple(out_chw[0, 0]) == (5, 15, 25)

        # 4D batched numpy
        batch = np.zeros((2, 8, 10, 3), dtype=np.uint8)
        batch[0, :, :, :] = [1, 2, 3]
        out_batch = to_rgb_uint8_numpy(batch)
        assert out_batch.shape == (8, 10, 3)
        assert tuple(out_batch[0, 0]) == (1, 2, 3)

    def test_tensor_to_numpy_image_normalized_grad_4d_and_channels(self):
        # Normalized 4D tensor with requires_grad=True
        t_norm = torch.linspace(-2.0, 2.5, 1 * 3 * 16 * 12).reshape(1, 3, 16, 12)
        t_norm = t_norm.clone().requires_grad_(True)
        out = tensor_to_numpy_image(t_norm)
        assert out.shape == (16, 12, 3)
        assert out.dtype == np.uint8
        assert out.min() == 0
        assert out.max() == 255

        # Same via to_rgb_uint8_numpy and to_rgb_pil
        assert np.array_equal(to_rgb_uint8_numpy(t_norm), out)
        pil_out = to_rgb_pil(t_norm)
        assert pil_out.mode == "RGB"
        assert pil_out.size == (12, 16)

        # Exact denormalization with mean/std
        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)
        raw = torch.tensor([0.2, 0.5, 0.8]).view(3, 1, 1).expand(3, 6, 8)
        mean_t = torch.tensor(mean).view(3, 1, 1)
        std_t = torch.tensor(std).view(3, 1, 1)
        normed = (raw - mean_t) / std_t
        denorm = tensor_to_numpy_image(normed, mean=mean, std=std)
        assert denorm.shape == (6, 8, 3)
        assert tuple(denorm[0, 0]) == (51, 128, 204)

        # Grayscale 1-channel and RGBA 4-channel tensors + bfloat16
        t_gray = torch.full((1, 8, 10), 0.5, dtype=torch.bfloat16)
        out_gray = tensor_to_numpy_image(t_gray)
        assert out_gray.shape == (8, 10, 3)
        assert out_gray.dtype == np.uint8

        t_rgba = torch.full((4, 8, 10), 1.0, dtype=torch.float16)
        out_rgba = tensor_to_numpy_image(t_rgba)
        assert out_rgba.shape == (8, 10, 3)
        assert out_rgba[0, 0, 0] == 255

        # Constant negative tensor (no div-by-zero)
        t_const = torch.full((3, 8, 8), -1.5)
        out_const = tensor_to_numpy_image(t_const)
        assert out_const.shape == (8, 8, 3)
        assert out_const.max() == 0

    def test_image_utils_error_cases(self):
        with pytest.raises(TypeError):
            tensor_to_numpy_image(np.zeros((8, 8, 3), dtype=np.uint8))  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            tensor_to_numpy_image(torch.zeros((0, 3, 8, 8)))
        with pytest.raises(ValueError):
            tensor_to_numpy_image(torch.zeros((5, 8, 8)))
        with pytest.raises(ValueError):
            tensor_to_numpy_image(torch.zeros((8,)))
        with pytest.raises(TypeError):
            to_rgb_uint8_numpy(12345)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            to_rgb_pil(12345)  # type: ignore[arg-type]


# ===========================================================================
# 2. validate_compatibility & AutoTrainer.fit() integration
# ===========================================================================


class _DummyLitModel(pl.LightningModule):
    def __init__(self, num_classes: int = 4, ignore_index: int | None = None):
        super().__init__()
        self.save_hyperparameters()
        self.layer = nn.Linear(4, num_classes)

    def forward(self, x):
        return self.layer(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        loss = nn.functional.cross_entropy(self(x), y)
        self.log("train/loss", loss)
        return loss

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.01)


class _DummyDataModule(pl.LightningDataModule):
    def __init__(
        self,
        *,
        num_classes: int | None = None,
        num_labels: int | None = None,
        ignore_index: int | None = None,
        setup_num_classes: int | None = None,
    ):
        super().__init__()
        if num_classes is not None:
            self.num_classes = num_classes
        if num_labels is not None:
            self.num_labels = num_labels
        if ignore_index is not None:
            self.ignore_index = ignore_index
        self._setup_num_classes = setup_num_classes

    def setup(self, stage: str | None = None):
        if self._setup_num_classes is not None:
            self.num_classes = self._setup_num_classes
        n_cls = getattr(self, "num_classes", 4)
        self._ds = TensorDataset(torch.randn(4, 4), torch.randint(0, n_cls, (4,)))

    def train_dataloader(self):
        return DataLoader(self._ds, batch_size=2)


class TestValidateCompatibility:
    """Tests for validate_compatibility and AutoTrainer integration."""

    def test_exported_from_top_level_and_training(self):
        assert at.validate_compatibility is validate_compatibility

    def test_matching_settings_pass(self):
        model = _DummyLitModel(num_classes=5, ignore_index=255)
        dm = _DummyDataModule(num_classes=5, ignore_index=255)
        validate_compatibility(model, dm)

        # Multi-label datamodule exposing num_labels
        dm_ml = _DummyDataModule(num_labels=5)
        validate_compatibility(model, dm_ml)

    def test_missing_or_none_settings_are_noop(self):
        model = _DummyLitModel(num_classes=5)
        dm_empty = _DummyDataModule()
        validate_compatibility(model, dm_empty)
        validate_compatibility(None, dm_empty)
        validate_compatibility(model, None)

        # Property raising before setup() should not fail validation
        class _RaisingPropDM:
            @property
            def num_classes(self):
                raise RuntimeError("call setup first")

        validate_compatibility(model, _RaisingPropDM())

        # Booleans must not be mistaken for ints
        validate_compatibility(
            types.SimpleNamespace(num_classes=True),
            types.SimpleNamespace(num_classes=2),
        )

    def test_mismatched_num_classes_raises_value_error(self):
        model = _DummyLitModel(num_classes=10)
        dm = _DummyDataModule(num_classes=5)
        with pytest.raises(ValueError, match="num_classes=10.*num_classes=5"):
            validate_compatibility(model, dm)

        dm_ml = _DummyDataModule(num_labels=7)
        with pytest.raises(ValueError, match="num_classes=10.*num_labels=7"):
            validate_compatibility(model, dm_ml)

    def test_mismatched_ignore_index_raises_value_error(self):
        model = _DummyLitModel(num_classes=5, ignore_index=255)
        dm = _DummyDataModule(num_classes=5, ignore_index=-1)
        with pytest.raises(ValueError, match="ignore_index=255.*ignore_index=-1"):
            validate_compatibility(model, dm)

    def test_auto_trainer_fit_validates_pre_setup_and_post_setup(self, monkeypatch):
        # 1. Pre-setup mismatch fails immediately before super().fit or tuning
        super_fit_called = False

        def fake_super_fit(self, *args, **kwargs):
            nonlocal super_fit_called
            super_fit_called = True

        monkeypatch.setattr(pl.Trainer, "fit", fake_super_fit)

        trainer = AutoTrainer(
            max_epochs=1,
            accelerator="cpu",
            logger=False,
            enable_checkpointing=False,
            tuner_config=False,
        )
        with pytest.raises(ValueError, match="num_classes=4.*num_classes=9"):
            trainer.fit(
                _DummyLitModel(num_classes=4),
                datamodule=_DummyDataModule(num_classes=9),
            )
        assert super_fit_called is False

        # Matching / unset datamodule proceeds cleanly
        trainer.fit(_DummyLitModel(num_classes=4), datamodule=_DummyDataModule())
        assert super_fit_called is True

    def test_auto_trainer_fit_catches_mismatch_after_datamodule_setup(self):
        trainer = AutoTrainer(
            max_epochs=1,
            accelerator="cpu",
            devices=1,
            logger=False,
            enable_checkpointing=False,
            tuner_config=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        model = _DummyLitModel(num_classes=3)
        # num_classes is only discovered during datamodule.setup("fit")
        dm = _DummyDataModule(setup_num_classes=6)

        with pytest.raises(ValueError, match="num_classes=3.*num_classes=6"):
            trainer.fit(model, datamodule=dm)


# ===========================================================================
# 3. Export metadata embedding & load_export_metadata
# ===========================================================================


class _PlainLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class TestExportMetadata:
    """Tests for ONNX & TorchScript metadata embedding and loading."""

    def test_load_export_metadata_exported(self):
        assert at.load_export_metadata is load_export_metadata

    def test_extract_export_metadata_rich_classifier(self):
        model = at.ImageClassifier(
            backbone=at.BackboneConfig(model_name="resnet18", pretrained=False),
            num_classes=5,
            transform_config=TransformConfig(use_timm_config=False, image_size=128),
            compile_model=False,
            seed=None,
            deterministic=False,
        )
        model.class_names = ["cat", "dog", "bird", "fish", "frog"]

        meta = _extract_export_metadata(model)
        assert meta["task_class"] == "ImageClassifier"
        assert meta["backbone"] == "resnet18"
        assert meta["backbone_name"] == "resnet18"
        assert meta["num_classes"] == 5
        assert meta["class_names"] == ["cat", "dog", "bird", "fish", "frog"]
        assert meta["image_size"] == 128
        assert "data_config" in meta
        assert meta["data_config"]["mean"] == [0.485, 0.456, 0.406]
        assert meta["data_config"]["std"] == [0.229, 0.224, 0.225]
        assert meta["data_config"]["interpolation"] == "bicubic"
        assert meta["data_config"]["crop_pct"] == 0.875
        assert meta["autotimm_version"] == at.__version__
        # Must be strictly JSON-serializable
        assert json.loads(json.dumps(meta)) == meta

    def test_torchscript_metadata_roundtrip_and_plain_fallback(self, tmp_path):
        model = at.ImageClassifier(
            backbone=at.BackboneConfig(model_name="resnet18", pretrained=False),
            num_classes=6,
            transform_config=TransformConfig(use_timm_config=False, image_size=64),
            compile_model=False,
            seed=None,
            deterministic=False,
        )
        model.eval()
        example_input = torch.randn(1, 3, 64, 64)
        ts_path = tmp_path / "classifier.pt"

        export_to_torchscript(
            model, ts_path, example_input=example_input, optimize=False
        )
        meta = load_export_metadata(ts_path)
        assert meta["task_class"] == "ImageClassifier"
        assert meta["backbone"] == "resnet18"
        assert meta["num_classes"] == 6
        assert meta["image_size"] == 64
        assert meta["data_config"]["mean"] == [0.485, 0.456, 0.406]
        assert meta["autotimm_version"] == at.__version__

        # Exported model still loads and runs inference cleanly
        loaded = load_torchscript(ts_path)
        with torch.no_grad():
            assert loaded(example_input).shape == (1, 6)

        # TorchScript file saved without metadata returns {}
        from autotimm.export._export import _get_jit_fn

        plain = _PlainLinear().eval()
        jit_trace = _get_jit_fn("trace", "torch.jit._trace")
        jit_save = _get_jit_fn("save", "torch.jit._serialization")
        traced = jit_trace(plain, torch.randn(1, 4))
        raw_ts = tmp_path / "plain.pt"
        jit_save(traced, str(raw_ts))
        assert load_export_metadata(raw_ts) == {}

    @pytest.mark.skipif(not HAS_ONNX, reason="onnx/onnxruntime not installed")
    def test_onnx_metadata_roundtrip_and_plain_fallback(self, tmp_path):
        model = at.ImageClassifier(
            backbone=at.BackboneConfig(model_name="resnet18", pretrained=False),
            num_classes=4,
            transform_config=TransformConfig(use_timm_config=False, image_size=64),
            compile_model=False,
            seed=None,
            deterministic=False,
        )
        model.eval()
        example_input = torch.randn(1, 3, 64, 64)
        onnx_path = tmp_path / "classifier.onnx"

        export_to_onnx(model, onnx_path, example_input=example_input)

        # Metadata readable via load_export_metadata and via onnx.load directly
        meta = load_export_metadata(onnx_path)
        assert meta["task_class"] == "ImageClassifier"
        assert meta["backbone"] == "resnet18"
        assert meta["num_classes"] == 4
        assert meta["image_size"] == 64
        assert meta["data_config"]["mean"] == [0.485, 0.456, 0.406]
        assert meta["autotimm_version"] == at.__version__

        onnx_model = onnx.load(str(onnx_path))
        onnx.checker.check_model(onnx_model)
        props = {p.key: p.value for p in onnx_model.metadata_props}
        assert "autotimm_metadata" in props
        assert json.loads(props["autotimm_metadata"]) == meta

        # Inference session still works
        session = load_onnx(onnx_path)
        inp_name = session.get_inputs()[0].name
        outs = session.run(None, {inp_name: example_input.numpy()})
        assert outs[0].shape == (1, 4)

        # Plain ONNX file without metadata_props returns {}
        plain = _PlainLinear().eval()
        raw_onnx = tmp_path / "plain.onnx"
        torch.onnx.export(plain, torch.randn(1, 4), str(raw_onnx), dynamo=False)
        assert load_export_metadata(raw_onnx) == {}

    def test_load_export_metadata_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_export_metadata(tmp_path / "does_not_exist.pt")


# ===========================================================================
# 4. Unified CLI subcommands & deduplicated hparams helper
# ===========================================================================


class TestUnifiedCLIAndSharedHparams:
    """Tests for unified autotimm CLI subcommand dispatch and shared hparams helpers."""

    @pytest.mark.parametrize(
        ("subcmd", "target_module"),
        [
            ("export-onnx", "autotimm.export.export_onnx"),
            ("export-jit", "autotimm.export.export_jit"),
            ("interpret", "autotimm.cli.interpret_cli"),
        ],
    )
    def test_unified_cli_dispatches_subcommands(
        self, monkeypatch, subcmd, target_module
    ):
        import importlib

        mod = importlib.import_module(target_module)
        captured_argv: list[str] = []

        def fake_main():
            captured_argv.extend(sys.argv)

        monkeypatch.setattr(mod, "main", fake_main)

        # Explicit args list: subcommand stripped and original sys.argv restored
        orig_argv = list(sys.argv)
        _cli.main([subcmd, "--checkpoint", "m.ckpt", "--output", "m.out"])
        assert captured_argv == [
            f"autotimm {subcmd}",
            "--checkpoint",
            "m.ckpt",
            "--output",
            "m.out",
        ]
        assert sys.argv == orig_argv

        # Reading directly from sys.argv (args=None)
        captured_argv.clear()
        monkeypatch.setattr(sys, "argv", ["autotimm", subcmd, "--help"])
        _cli.main()
        assert captured_argv == [f"autotimm {subcmd}", "--help"]
        assert sys.argv == ["autotimm", subcmd, "--help"]

    def test_unified_cli_delegates_lightning_subcommands_to_autotimm_cli(
        self, monkeypatch
    ):
        cli_calls: list[dict[str, Any]] = []

        def fake_autotimm_cli(**kwargs):
            cli_calls.append(kwargs)
            return MagicMock()

        monkeypatch.setattr(_cli, "AutoTimmCLI", fake_autotimm_cli)

        _cli.main(["fit", "--config", "cfg.yaml"])
        assert len(cli_calls) == 1
        assert cli_calls[0]["args"] == ["fit", "--config", "cfg.yaml"]
        assert cli_calls[0]["trainer_class"] is AutoTrainer

        cli_calls.clear()
        monkeypatch.setattr(
            sys, "argv", ["autotimm", "validate", "--config", "cfg.yaml"]
        )
        _cli.main()
        assert len(cli_calls) == 1
        assert "args" not in cli_calls[0]

    def test_interpret_cli_reuses_export_cli_common_helpers(self, tmp_path):
        assert interpret_cli.TASK_CLASS_MAP is _export_cli_common.TASK_CLASS_MAP
        assert (
            interpret_cli._parse_hparams_yaml is _export_cli_common.parse_hparams_yaml
        )
        assert interpret_cli._get_hparams is _export_cli_common.get_hparams
        assert (
            interpret_cli._resolve_task_class is _export_cli_common.resolve_task_class
        )
        assert (
            interpret_cli._build_overrides_from_hparams
            is _export_cli_common.build_load_overrides
        )
        assert interpret_cli._unwrap_hparams is _export_cli_common._unwrap_hparams

        # Verify init_args unwrapping preserves top-level seed_everything
        hp_file = tmp_path / "hparams.yaml"
        hp_file.write_text(
            "seed_everything: 99\n"
            "init_args:\n"
            "  backbone: resnet18\n"
            "  strides: !!python/tuple [8, 16, 32]\n"
        )
        hp = _export_cli_common.get_hparams(str(hp_file), "unused.ckpt")
        assert hp["backbone"] == "resnet18"
        assert hp["strides"] == (8, 16, 32)
        assert hp["seed_everything"] == 99


# ===========================================================================
# 5. Packaging & Typing QoL
# ===========================================================================


class TestPackagingAndTyping:
    """Tests for PEP 561 py.typed marker and clean pyproject.toml metadata."""

    def test_py_typed_marker_exists_and_packaged(self):
        repo_root = Path(__file__).resolve().parent.parent
        py_typed = repo_root / "src" / "autotimm" / "py.typed"
        assert py_typed.is_file()

        try:
            import tomllib
        except ModuleNotFoundError:  # Python 3.10
            import tomli as tomllib

        pyproject = tomllib.loads(
            (repo_root / "pyproject.toml").read_text(encoding="utf-8")
        )
        pkg_data = (
            pyproject.get("tool", {}).get("setuptools", {}).get("package-data", {})
        )
        assert "py.typed" in pkg_data.get("autotimm", [])

    def test_optional_all_has_no_redundant_core_dependencies(self):
        import re

        try:
            import tomllib
        except ModuleNotFoundError:  # Python 3.10
            import tomli as tomllib

        repo_root = Path(__file__).resolve().parent.parent
        pyproject = tomllib.loads(
            (repo_root / "pyproject.toml").read_text(encoding="utf-8")
        )

        def _pkg_name(spec: str) -> str:
            return re.split(r"[<>=!~;\[\s]", spec.strip(), maxsplit=1)[0].lower()

        core_pkgs = {_pkg_name(d) for d in pyproject["project"]["dependencies"]}
        all_extra = pyproject["project"]["optional-dependencies"]["all"]
        all_pkgs = {_pkg_name(d) for d in all_extra}

        overlap = core_pkgs & all_pkgs
        assert overlap == set(), f"Redundant core deps in [all]: {overlap}"
