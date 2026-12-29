"""Regression tests for bugs fixed in autotimm.export and autotimm.flow."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
import yaml
from torch import nn

from autotimm.core.backbone import FeatureBackboneConfig
from autotimm.export._export import (
    _DetectionForwardWrapper,
    _ForwardWrapper,
    _InstanceDetectionForwardWrapper,
    _YOLOXForwardWrapper,
    _get_detection_output_names,
    _unwrap_compiled,
    export_to_onnx,
    export_to_torchscript,
    validate_onnx_export,
    validate_torchscript_export,
)
from autotimm.export._export_cli_common import (
    build_load_overrides,
    get_hparams,
    parse_hparams_yaml,
    resolve_input_size,
)
from autotimm.tasks.object_detection import ObjectDetector

try:
    import onnxruntime as ort  # noqa: F401

    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False


# ============================================================================
# Helpers
# ============================================================================


class _FakeCompiledModule(nn.Module):
    """Simulates a torch.compile()-wrapped OptimizedModule exposing _orig_mod."""

    def __init__(self, orig_mod: nn.Module):
        super().__init__()
        self._orig_mod = orig_mod

    def forward(self, *args, **kwargs):
        return self._orig_mod(*args, **kwargs)


class _TwoInputModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 3)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return self.linear(a + b)


class _NestedOutputModel(nn.Module):
    """Returns nested lists with None, mirroring ObjectDetector(detection_arch='yolox')."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, kernel_size=1)

    def forward(self, x: torch.Tensor):
        y = self.conv(x)
        return ([y, y * 2.0], [y + 1.0, y - 1.0], None)


class _FlatOutputWrapper(nn.Module):
    def __init__(self, inner: _NestedOutputModel):
        super().__init__()
        self.conv = inner.conv

    def forward(self, x: torch.Tensor):
        y = self.conv(x)
        return (y, y * 2.0, y + 1.0, y - 1.0)


# ============================================================================
# 1. autotimm.export._export regressions
# ============================================================================


def test_object_detector_yolox_output_names_and_wrapper():
    """ObjectDetector(detection_arch='yolox') should export 2*len(strides) outputs."""
    model = ObjectDetector(
        backbone=FeatureBackboneConfig(model_name="resnet18", pretrained=False),
        num_classes=5,
        detection_arch="yolox",
        fpn_channels=32,
        head_num_convs=1,
        compile_model=False,
        seed=None,
        deterministic=False,
    )
    model.eval()

    names = _get_detection_output_names(model)
    assert len(names) == 10
    assert names == [f"cls_l{i}" for i in range(5)] + [f"reg_l{i}" for i in range(5)]

    # Dynamic stride count should be respected
    model_custom = types.SimpleNamespace(
        detection_arch="yolox", strides=(8, 16, 32), head=model.head
    )
    assert _get_detection_output_names(model_custom) == [
        "cls_l0",
        "cls_l1",
        "cls_l2",
        "reg_l0",
        "reg_l1",
        "reg_l2",
    ]

    wrapper = _DetectionForwardWrapper(model)
    assert wrapper.is_yolox is True
    x = torch.randn(1, 3, 256, 256)
    with torch.inference_mode():
        flat_out = wrapper(x)
    assert isinstance(flat_out, tuple)
    assert len(flat_out) == 10


def test_object_detector_yolox_torchscript_export_and_validate(tmp_path):
    """End-to-end TorchScript export + validation for ObjectDetector(detection_arch='yolox')."""
    model = ObjectDetector(
        backbone=FeatureBackboneConfig(model_name="resnet18", pretrained=False),
        num_classes=4,
        detection_arch="yolox",
        fpn_channels=32,
        head_num_convs=1,
        compile_model=False,
        seed=None,
        deterministic=False,
    )
    model.eval()
    example_input = torch.randn(1, 3, 256, 256)
    save_path = tmp_path / "yolox_objdet.pt"

    scripted = export_to_torchscript(
        model,
        save_path,
        example_input=example_input,
        optimize=False,
    )
    assert save_path.exists()
    assert validate_torchscript_export(
        model, scripted, example_input, rtol=1e-4, atol=1e-4
    )


@pytest.mark.skipif(not HAS_ONNX, reason="onnx/onnxruntime not installed")
def test_object_detector_yolox_onnx_export_and_validate(tmp_path):
    """End-to-end ONNX export + validation for ObjectDetector(detection_arch='yolox')."""
    model = ObjectDetector(
        backbone=FeatureBackboneConfig(model_name="resnet18", pretrained=False),
        num_classes=4,
        detection_arch="yolox",
        fpn_channels=32,
        head_num_convs=1,
        compile_model=False,
        seed=None,
        deterministic=False,
    )
    model.eval()
    example_input = torch.randn(1, 3, 256, 256)
    save_path = tmp_path / "yolox_objdet.onnx"

    export_to_onnx(model, save_path, example_input=example_input)
    assert save_path.exists()
    assert validate_onnx_export(model, save_path, example_input, rtol=1e-4, atol=1e-4)


def test_fcos_and_yolox_detector_output_names():
    """Verify output names for FCOS ObjectDetector, InstanceSegmentor, and YOLOXDetector."""

    class ObjectDetectorStub:
        detection_arch = "fcos"
        strides = (8, 16, 32, 64, 128)

    ObjectDetectorStub.__name__ = "ObjectDetector"
    assert len(_get_detection_output_names(ObjectDetectorStub())) == 15

    class InstanceSegmentorStub:
        strides = (8, 16, 32, 64, 128)

    InstanceSegmentorStub.__name__ = "InstanceSegmentor"
    assert len(_get_detection_output_names(InstanceSegmentorStub())) == 15

    class YOLOXDetectorStub:
        strides = (8, 16, 32)

    YOLOXDetectorStub.__name__ = "YOLOXDetector"
    assert _get_detection_output_names(YOLOXDetectorStub()) == [
        "cls_l0",
        "cls_l1",
        "cls_l2",
        "reg_l0",
        "reg_l1",
        "reg_l2",
    ]


def test_unwrap_compiled_in_all_export_wrappers():
    """All export wrappers must unwrap torch.compile (_orig_mod) submodules."""
    orig_bb = nn.Identity()
    orig_fpn = nn.Identity()
    orig_neck = nn.Identity()
    orig_head = nn.Linear(4, 2)

    class YOLOXHead(nn.Module):
        def forward(self, feats):
            return ([feats], [feats])

    orig_yolox_head = YOLOXHead()

    compiled_bb = _FakeCompiledModule(orig_bb)
    compiled_fpn = _FakeCompiledModule(orig_fpn)
    compiled_neck = _FakeCompiledModule(orig_neck)
    compiled_head = _FakeCompiledModule(orig_head)
    compiled_yolox_head = _FakeCompiledModule(orig_yolox_head)

    # _unwrap_compiled handles single and nested wrapping
    assert _unwrap_compiled(compiled_bb) is orig_bb
    assert _unwrap_compiled(_FakeCompiledModule(compiled_bb)) is orig_bb
    assert _unwrap_compiled(orig_bb) is orig_bb

    # _ForwardWrapper
    fwd = _ForwardWrapper(
        types.SimpleNamespace(backbone=compiled_bb, head=compiled_head)
    )
    assert fwd.backbone is orig_bb
    assert fwd.head is orig_head

    # _DetectionForwardWrapper (FCOS)
    det_fcos = _DetectionForwardWrapper(
        types.SimpleNamespace(
            backbone=compiled_bb,
            fpn=compiled_fpn,
            head=compiled_head,
            detection_arch="fcos",
        )
    )
    assert det_fcos.backbone is orig_bb
    assert det_fcos.fpn is orig_fpn
    assert det_fcos.head is orig_head
    assert det_fcos.is_yolox is False

    # _DetectionForwardWrapper detects compiled YOLOXHead even without detection_arch attr
    det_yolox = _DetectionForwardWrapper(
        types.SimpleNamespace(
            backbone=compiled_bb,
            fpn=compiled_fpn,
            head=compiled_yolox_head,
        )
    )
    assert det_yolox.head is orig_yolox_head
    assert det_yolox.is_yolox is True

    # _InstanceDetectionForwardWrapper
    inst = _InstanceDetectionForwardWrapper(
        types.SimpleNamespace(
            backbone=compiled_bb,
            fpn=compiled_fpn,
            detection_head=compiled_head,
        )
    )
    assert inst.backbone is orig_bb
    assert inst.fpn is orig_fpn
    assert inst.detection_head is orig_head

    # _YOLOXForwardWrapper
    yolox = _YOLOXForwardWrapper(
        types.SimpleNamespace(
            backbone=compiled_bb,
            neck=compiled_neck,
            head=compiled_yolox_head,
        )
    )
    assert yolox.backbone is orig_bb
    assert yolox.neck is orig_neck
    assert yolox.head is orig_yolox_head


def test_validate_torchscript_export_tuple_input_and_nested_outputs(tmp_path):
    """validate_torchscript_export supports tuple inputs and recursively flattened outputs."""
    # Tuple input
    two_in = _TwoInputModel().eval()
    ex_tuple = (torch.randn(2, 4), torch.randn(2, 4))
    scripted_two = export_to_torchscript(
        two_in,
        tmp_path / "two_in.pt",
        example_input=ex_tuple,
        optimize=False,
        wrap_model=False,
    )
    assert validate_torchscript_export(two_in, scripted_two, ex_tuple)

    # Nested list + None output vs flat tuple scripted output
    nested = _NestedOutputModel().eval()
    flat_wrapper = _FlatOutputWrapper(nested).eval()
    ex_img = torch.randn(1, 3, 16, 16)
    scripted_flat = export_to_torchscript(
        flat_wrapper,
        tmp_path / "nested_flat.pt",
        example_input=ex_img,
        optimize=False,
        wrap_model=False,
    )
    assert validate_torchscript_export(nested, scripted_flat, ex_img)

    # Unsupported output type returns False with warning
    class _DictModel(nn.Module):
        def forward(self, x):
            return {"out": x}

    with pytest.warns(UserWarning, match="Cannot validate output type"):
        assert validate_torchscript_export(_DictModel(), _DictModel(), ex_img) is False


@pytest.mark.skipif(not HAS_ONNX, reason="onnx/onnxruntime not installed")
def test_validate_onnx_export_requires_grad_and_nested_outputs(tmp_path):
    """validate_onnx_export handles requires_grad=True inputs and nested+None outputs."""
    nested = _NestedOutputModel().eval()
    flat_wrapper = _FlatOutputWrapper(nested).eval()
    onnx_path = tmp_path / "nested.onnx"

    export_input = torch.randn(1, 3, 16, 16)
    export_to_onnx(
        flat_wrapper,
        onnx_path,
        example_input=export_input,
        output_names=["o0", "o1", "o2", "o3"],
        wrap_model=False,
    )

    # Pass an input with requires_grad=True (previously crashed with .numpy() RuntimeError)
    grad_input = torch.randn(1, 3, 16, 16, requires_grad=True)
    assert validate_onnx_export(nested, onnx_path, grad_input, rtol=1e-4, atol=1e-4)


# ============================================================================
# 2. autotimm.export._export_cli_common / export_jit / export_onnx regressions
# ============================================================================


def test_parse_hparams_yaml_python_tuple_and_rejects_unsafe_tags(tmp_path):
    """parse_hparams_yaml supports !!python/tuple safely while rejecting arbitrary objects."""
    safe_yaml = tmp_path / "hparams.yaml"
    safe_yaml.write_text(
        "backbone: resnet18\n"
        "num_classes: 10\n"
        "image_size: 320\n"
        "strides: !!python/tuple\n"
        "  - 8\n"
        "  - 16\n"
        "  - 32\n"
        "regress_ranges: !!python/tuple\n"
        "  - !!python/tuple [-1, 64]\n"
        "  - !!python/tuple [64, 128]\n"
    )
    parsed = parse_hparams_yaml(str(safe_yaml))
    assert parsed["backbone"] == "resnet18"
    assert parsed["strides"] == (8, 16, 32)
    assert isinstance(parsed["strides"], tuple)
    assert parsed["regress_ranges"] == ((-1, 64), (64, 128))

    # Arbitrary code execution tags MUST still be blocked
    unsafe_yaml = tmp_path / "unsafe.yaml"
    unsafe_yaml.write_text("bad: !!python/object/apply:os.system ['echo hacked']\n")
    with pytest.raises(yaml.YAMLError):
        parse_hparams_yaml(str(unsafe_yaml))


def test_resolve_input_size_no_double_load_and_precedence(tmp_path):
    """resolve_input_size reads hparams directly without loading the model."""
    mock_cls = MagicMock()
    mock_cls.load_from_checkpoint.side_effect = AssertionError(
        "load_from_checkpoint must not be called by resolve_input_size"
    )

    # 1. Explicit size always overrides hparams
    assert (
        resolve_input_size(
            checkpoint_path="unused.ckpt",
            task_class=mock_cls,
            default_size=224,
            hp={"image_size": 256},
            explicit_size=384,
        )
        == 384
    )

    # 2. Reads nested init_args.image_size from hp
    assert (
        resolve_input_size(
            checkpoint_path="unused.ckpt",
            task_class=mock_cls,
            default_size=224,
            hp={"class_path": "foo", "init_args": {"image_size": (320, 320)}},
            explicit_size=None,
        )
        == 320
    )

    # 3. Reads from hparams.yaml file (with init_args) without checkpoint load
    hp_file = tmp_path / "hparams.yaml"
    hp_file.write_text("init_args:\n  backbone: resnet18\n  image_size: 512\n")
    assert (
        resolve_input_size(
            checkpoint_path="unused.ckpt",
            task_class=mock_cls,
            default_size=224,
            hparams_yaml=str(hp_file),
        )
        == 512
    )
    assert get_hparams(str(hp_file), "unused.ckpt")["backbone"] == "resnet18"
    assert build_load_overrides(
        {"init_args": {"backbone": "resnet18", "num_classes": 5}}
    ) == {
        "backbone": "resnet18",
        "num_classes": 5,
        "compile_model": False,
    }

    # 4. Falls back to default_size when image_size is absent
    assert (
        resolve_input_size(
            checkpoint_path="unused.ckpt",
            task_class=mock_cls,
            default_size=224,
            hp={"backbone": "resnet18"},
            explicit_size=None,
        )
        == 224
    )
    mock_cls.load_from_checkpoint.assert_not_called()


@pytest.mark.parametrize(
    "cli_module_name,export_fn_name",
    [
        ("autotimm.export.export_jit", "export_checkpoint_to_torchscript"),
        ("autotimm.export.export_onnx", "export_checkpoint_to_onnx"),
    ],
)
def test_export_clis_honor_explicit_input_size_and_avoid_double_load(
    cli_module_name, export_fn_name, tmp_path, monkeypatch
):
    """Both export_jit and export_onnx honor explicit --input-size and never double-load."""
    import importlib

    cli_mod = importlib.import_module(cli_module_name)
    hp_file = tmp_path / "hparams.yaml"
    hp_file.write_text("backbone: resnet18\nnum_classes: 10\nimage_size: 256\n")
    ckpt_file = tmp_path / "model.ckpt"
    ckpt_file.write_bytes(b"placeholder")
    out_file = tmp_path / "model.out"

    fake_cls = MagicMock()
    fake_cls.load_from_checkpoint.side_effect = AssertionError(
        "CLI must not instantiate model via load_from_checkpoint directly"
    )
    export_mock = MagicMock()

    monkeypatch.setattr(cli_mod, "_resolve_task_class", lambda name: fake_cls)
    monkeypatch.setattr(cli_mod, export_fn_name, export_mock)

    # Case A: explicit --input-size 384 overrides hparams image_size 256
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prog",
            "--checkpoint",
            str(ckpt_file),
            "--output",
            str(out_file),
            "--hparams-yaml",
            str(hp_file),
            "--input-size",
            "384",
        ],
    )
    cli_mod.main()
    assert export_mock.call_count == 1
    assert export_mock.call_args.kwargs["example_input"].shape == (1, 3, 384, 384)

    # Case B: omitting --input-size uses hparams image_size 256
    export_mock.reset_mock()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prog",
            "--checkpoint",
            str(ckpt_file),
            "--output",
            str(out_file),
            "--hparams-yaml",
            str(hp_file),
        ],
    )
    cli_mod.main()
    assert export_mock.call_count == 1
    assert export_mock.call_args.kwargs["example_input"].shape == (1, 3, 256, 256)

    # Case C: omitting --input-size with no image_size in hparams falls back to 224
    hp_no_size = tmp_path / "hparams_nosize.yaml"
    hp_no_size.write_text("backbone: resnet18\n")
    export_mock.reset_mock()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prog",
            "--checkpoint",
            str(ckpt_file),
            "--output",
            str(out_file),
            "--hparams-yaml",
            str(hp_no_size),
        ],
    )
    cli_mod.main()
    assert export_mock.call_count == 1
    assert export_mock.call_args.kwargs["example_input"].shape == (1, 3, 224, 224)
    fake_cls.load_from_checkpoint.assert_not_called()


# ============================================================================
# 3. autotimm.flow.tensorrt_convert regressions
# ============================================================================


def _make_fake_trt(input_shapes: list[tuple[str, tuple[int, ...]]]):
    """Build a minimal fake tensorrt module for unit testing convert()."""
    fake_trt = types.ModuleType("tensorrt")
    fake_trt.Logger = MagicMock()
    fake_trt.Logger.WARNING = 1
    fake_trt.NetworkDefinitionCreationFlag = types.SimpleNamespace(EXPLICIT_BATCH=0)
    fake_trt.MemoryPoolType = types.SimpleNamespace(WORKSPACE=0)

    inputs = [
        types.SimpleNamespace(name=name, shape=shape) for name, shape in input_shapes
    ]
    network = MagicMock()
    network.num_inputs = len(inputs)
    network.get_input.side_effect = lambda idx: inputs[idx]

    profile = MagicMock()
    config = MagicMock()
    builder = MagicMock()
    builder.create_network.return_value = network
    builder.create_builder_config.return_value = config
    builder.create_optimization_profile.return_value = profile
    builder.build_serialized_network.return_value = b"FAKE_ENGINE_BYTES"

    parser = MagicMock()
    parser.parse_from_file.return_value = True

    fake_trt.Builder = MagicMock(return_value=builder)
    fake_trt.OnnxParser = MagicMock(return_value=parser)
    return fake_trt, builder, config, profile


def test_tensorrt_convert_dynamic_profile_and_mkdir(tmp_path, monkeypatch):
    """Dynamic batch & spatial dims attach an optimization profile and mkdir parent dirs."""
    from autotimm.flow import tensorrt_convert

    # Dynamic batch dim only
    fake_trt, builder, config, profile = _make_fake_trt([("input", (-1, 3, 224, 224))])
    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt)

    engine_out = tmp_path / "nested" / "engines" / "model.engine"
    result = tensorrt_convert.convert(
        "model.onnx", str(engine_out), workspace_gb=2, max_batch_size=16
    )

    assert result == str(engine_out)
    assert engine_out.exists()
    assert engine_out.read_bytes() == b"FAKE_ENGINE_BYTES"
    builder.create_optimization_profile.assert_called_once()
    profile.set_shape.assert_called_once_with(
        "input", (1, 3, 224, 224), (1, 3, 224, 224), (16, 3, 224, 224)
    )
    config.add_optimization_profile.assert_called_once_with(profile)

    # Dynamic batch + dynamic spatial dims
    fake_trt2, builder2, config2, profile2 = _make_fake_trt([("img", (-1, 3, -1, -1))])
    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt2)
    engine_out2 = tmp_path / "spatial.engine"
    tensorrt_convert.convert("m.onnx", str(engine_out2), max_batch_size=4)
    profile2.set_shape.assert_called_once_with(
        "img", (1, 3, 64, 64), (1, 3, 224, 224), (4, 3, 1024, 1024)
    )
    config2.add_optimization_profile.assert_called_once_with(profile2)

    # Static input should NOT attach an optimization profile
    fake_trt3, builder3, config3, _ = _make_fake_trt([("input", (1, 3, 224, 224))])
    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt3)
    tensorrt_convert.convert("m.onnx", str(tmp_path / "static.engine"))
    builder3.create_optimization_profile.assert_not_called()
    config3.add_optimization_profile.assert_not_called()


def test_tensorrt_convert_cli_max_batch_size(tmp_path, monkeypatch, capsys):
    """CLI accepts --max-batch-size and forwards it to convert()."""
    from autotimm.flow import tensorrt_convert

    captured = {}

    def fake_convert(onnx_path, engine_path, workspace_gb, max_batch_size):
        captured["args"] = (onnx_path, engine_path, workspace_gb, max_batch_size)
        return engine_path

    monkeypatch.setattr(tensorrt_convert, "convert", fake_convert)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tensorrt_convert",
            "--onnx",
            "in.onnx",
            "--output",
            "out.engine",
            "--workspace-gb",
            "4",
            "--max-batch-size",
            "32",
        ],
    )
    tensorrt_convert.main()
    assert captured["args"] == ("in.onnx", "out.engine", 4, 32)
    assert capsys.readouterr().out.strip() == "out.engine"


# ============================================================================
# 4. autotimm.flow.push_to_hub regressions
# ============================================================================


def _make_fake_hf_hub():
    """Create a mock huggingface_hub module that captures uploaded file contents."""
    uploaded: dict[str, bytes] = {}
    uploaded_paths: dict[str, str] = {}

    class FakeHfApi:
        def __init__(self, token=None):
            self.token = token

        def upload_file(self, path_or_fileobj, path_in_repo, repo_id, token=None):
            uploaded_paths[path_in_repo] = str(path_or_fileobj)
            uploaded[path_in_repo] = Path(path_or_fileobj).read_bytes()

    fake_mod = types.ModuleType("huggingface_hub")
    fake_mod.HfApi = FakeHfApi
    fake_mod.create_repo = MagicMock()
    return fake_mod, uploaded, uploaded_paths


def test_push_to_hub_never_uploads_raw_checkpoint_on_sanitization_error(
    tmp_path, monkeypatch
):
    """If checkpoint sanitization fails, push() must abort and never upload the raw file."""
    from autotimm.flow import push_to_hub

    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    bad_ckpt = ckpt_dir / "best-01.ckpt"
    bad_ckpt.write_bytes(b"corrupt_not_a_torch_checkpoint")

    fake_hf, uploaded, _ = _make_fake_hf_hub()
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    result = push_to_hub.push(
        {
            "repo_id": "user/model",
            "token": "hf_test",
            "ckpt_dir": str(ckpt_dir),
        }
    )
    assert "error" in result
    assert "Failed to sanitize checkpoint before upload" in result["error"]
    assert uploaded == {}


def test_push_to_hub_sanitization_preserves_model_ids_and_recurses(
    tmp_path, monkeypatch
):
    """Sanitizer preserves HF/timm IDs, strips local paths, and recurses into nested dicts."""
    from autotimm.flow import push_to_hub

    # Create an actual relative path on disk to test disk-existence path detection
    existing_dir = tmp_path / "local_ds"
    existing_dir.mkdir()
    existing_file = existing_dir / "train.csv"
    existing_file.write_text("a,b\n")
    monkeypatch.chdir(tmp_path)

    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    raw_ckpt = {
        "state_dict": {"w": torch.tensor([1.0])},
        "optimizer_states": [{"secret": "drop_me"}],
        "hyper_parameters": {
            "backbone": "hf-hub:timm/convnext_small.fb_in22k",
            "backbone_name": "hf_hub:org/custom-backbone",
            "model_name": "timm/resnet50.a1_in1k",
            "pretrained_repo": "facebook/convnext-tiny-224",
            "num_classes": 10,
            "data_dir": "/Users/alice/private_data",
            "abs_path": "/var/secret/file.txt",
            "home_path": "~/secret_project",
            "rel_dot": "./data/train",
            "rel_parent": "../other_project/data",
            "win_path": "C:\\Users\\alice\\data",
            "existing_rel": "local_ds/train.csv",
            "init_args": {
                "backbone": "timm/resnet18",
                "log_dir": "/tmp/logs",
                "nested_local": "~/my_weights.pt",
                "strides": (8, 16, 32),
            },
        },
    }
    torch.save(raw_ckpt, ckpt_dir / "best-epoch1.ckpt")

    hparams_file = tmp_path / "hparams.yaml"
    hparams_file.write_text(
        "backbone: hf-hub:timm/resnet50.a1_in1k\n"
        "model_name: org/my-detector\n"
        "strides: !!python/tuple\n"
        "  - 8\n"
        "  - 16\n"
        "  - 32\n"
        "data_dir: /Users/alice/coco\n"
        "win_file: C:\\\\data\\\\labels.json\n"
        "init_args:\n"
        "  backbone: timm/resnet18\n"
        "  output_dir: /tmp/out\n"
        "  local_ref: ./secret.txt\n"
    )

    fake_hf, uploaded, uploaded_paths = _make_fake_hf_hub()
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    result = push_to_hub.push(
        {
            "repo_id": "user/model",
            "token": "hf_test",
            "ckpt_dir": str(ckpt_dir),
            "hparams_path": str(hparams_file),
        }
    )
    assert result == {"success": True, "url": "https://huggingface.co/user/model"}

    # Verify uploaded checkpoint is sanitized
    sanitized_ckpt_path = tmp_path / "downloaded.ckpt"
    sanitized_ckpt_path.write_bytes(uploaded["pytorch_model.ckpt"])
    loaded_ckpt = torch.load(
        sanitized_ckpt_path, map_location="cpu", weights_only=False
    )
    assert "optimizer_states" not in loaded_ckpt
    hp = loaded_ckpt["hyper_parameters"]
    assert hp["backbone"] == "hf-hub:timm/convnext_small.fb_in22k"
    assert hp["backbone_name"] == "hf_hub:org/custom-backbone"
    assert hp["model_name"] == "timm/resnet50.a1_in1k"
    assert hp["pretrained_repo"] == "facebook/convnext-tiny-224"
    assert hp["num_classes"] == 10
    for stripped_key in (
        "data_dir",
        "abs_path",
        "home_path",
        "rel_dot",
        "rel_parent",
        "win_path",
        "existing_rel",
    ):
        assert stripped_key not in hp
    assert hp["init_args"] == {"backbone": "timm/resnet18", "strides": (8, 16, 32)}

    # Verify uploaded hparams.yaml handled !!python/tuple and recursive sanitization
    uploaded_hp = yaml.safe_load(uploaded["hparams.yaml"].decode("utf-8"))
    assert uploaded_hp["backbone"] == "hf-hub:timm/resnet50.a1_in1k"
    assert uploaded_hp["model_name"] == "org/my-detector"
    assert uploaded_hp["strides"] == [8, 16, 32]
    assert "data_dir" not in uploaded_hp
    assert "win_file" not in uploaded_hp
    assert uploaded_hp["init_args"] == {"backbone": "timm/resnet18"}

    # Verify all temporary files were cleaned up
    for temp_path in uploaded_paths.values():
        assert not os.path.exists(temp_path)


def test_push_to_hub_deterministic_checkpoint_selection(tmp_path):
    """_select_checkpoint prefers newest best-*.ckpt, then last.ckpt, then newest *.ckpt."""
    from autotimm.flow.push_to_hub import _select_checkpoint

    # 1. best-*.ckpt wins over last.ckpt and arbitrary ckpts; newest best-*.ckpt wins
    d1 = tmp_path / "d1"
    d1.mkdir()
    for name, mtime in [
        ("epoch-9.ckpt", 5000),
        ("last.ckpt", 4000),
        ("best-epoch1.ckpt", 2000),
        ("best-epoch2.ckpt", 3000),
    ]:
        p = d1 / name
        p.write_bytes(b"x")
        os.utime(p, (mtime, mtime))
    assert os.path.basename(_select_checkpoint(str(d1))) == "best-epoch2.ckpt"

    # 2. Without best-*.ckpt, last.ckpt wins over newer other ckpts
    d2 = tmp_path / "d2"
    d2.mkdir()
    for name, mtime in [("epoch-9.ckpt", 5000), ("last.ckpt", 1000)]:
        p = d2 / name
        p.write_bytes(b"x")
        os.utime(p, (mtime, mtime))
    assert os.path.basename(_select_checkpoint(str(d2))) == "last.ckpt"

    # 3. Without best-* or last.ckpt, newest *.ckpt wins
    d3 = tmp_path / "d3"
    d3.mkdir()
    for name, mtime in [("epoch-1.ckpt", 1000), ("epoch-2.ckpt", 2000)]:
        p = d3 / name
        p.write_bytes(b"x")
        os.utime(p, (mtime, mtime))
    assert os.path.basename(_select_checkpoint(str(d3))) == "epoch-2.ckpt"


def test_push_to_hub_model_card_usage_tags_yaml_escaping_and_cleanup(
    tmp_path, monkeypatch
):
    """Model card uses load_from_checkpoint, supports list/None tags, and escapes YAML safely."""
    from autotimm.flow import push_to_hub

    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    torch.save({"state_dict": {}, "hyper_parameters": {}}, ckpt_dir / "last.ckpt")

    fake_hf, uploaded, _ = _make_fake_hf_hub()
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    # Test task mapping, list tags, and YAML injection attempt in license + tags
    res = push_to_hub.push(
        {
            "repo_id": "user/det-model",
            "token": "hf_test",
            "ckpt_dir": str(ckpt_dir),
            "task_type": "Object Detection",
            "license": "mit\nevil_key: injected",
            "tags": ["vision: custom", "line1\n---\nevil: 1"],
        }
    )
    assert res["success"] is True
    card = uploaded["README.md"].decode("utf-8")
    assert 'ObjectDetector.load_from_checkpoint("pytorch_model.ckpt")' in card
    assert 'torch.load("pytorch_model.ckpt")' not in card

    # Parse frontmatter back as YAML using line-anchored delimiters and confirm no injected keys
    assert card.startswith("---\n")
    fm_body = card[4:].split("\n---\n", 1)[0]
    frontmatter = yaml.safe_load(fm_body)
    assert set(frontmatter.keys()) == {
        "library_name",
        "license",
        "tags",
        "datasets",
        "metrics",
    }
    assert "evil_key" not in frontmatter
    assert "evil" not in frontmatter
    assert "autotimm" in frontmatter["tags"]
    assert "vision: custom" in frontmatter["tags"]

    # Test tags=None and default fallback task class
    res2 = push_to_hub.push(
        {
            "repo_id": "user/cls-model",
            "token": "hf_test",
            "ckpt_dir": str(ckpt_dir),
            "task_type": "UnknownTask",
            "tags": None,
        }
    )
    assert res2["success"] is True
    card2 = uploaded["README.md"].decode("utf-8")
    assert 'ImageClassifier.load_from_checkpoint("pytorch_model.ckpt")' in card2

    # Test temp file cleanup even when README upload fails
    created_paths: list[str] = []

    class FailingHfApi:
        def __init__(self, token=None):
            pass

        def upload_file(self, path_or_fileobj, path_in_repo, repo_id, token=None):
            created_paths.append(str(path_or_fileobj))
            if path_in_repo == "README.md":
                raise RuntimeError("network error")

    fake_hf.HfApi = FailingHfApi
    hp_file = tmp_path / "hparams.yaml"
    hp_file.write_text("backbone: resnet18\n")
    res_fail = push_to_hub.push(
        {
            "repo_id": "user/fail-model",
            "token": "hf_test",
            "ckpt_dir": str(ckpt_dir),
            "hparams_path": str(hp_file),
        }
    )
    assert "error" in res_fail
    assert len(created_paths) == 3  # ckpt, hparams, README
    for p in created_paths:
        assert not os.path.exists(p), f"Temp file leaked: {p}"


def test_push_to_hub_cli_error_handling_and_hf_token_fallback(
    tmp_path, monkeypatch, capsys
):
    """CLI handles bad JSON, missing keys, and falls back to HF_TOKEN for --config/HF_PUSH_CFG."""
    from autotimm.flow import push_to_hub

    monkeypatch.delenv("HF_PUSH_CFG", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)

    # 1. Invalid JSON in --config
    monkeypatch.setattr(sys, "argv", ["push_to_hub", "--config", "{not-json"])
    with pytest.raises(SystemExit) as exc:
        push_to_hub.main()
    assert exc.value.code == 1
    out = json.loads(capsys.readouterr().out)
    assert "error" in out

    # 2. Missing required keys
    monkeypatch.setattr(
        sys, "argv", ["push_to_hub", "--config", json.dumps({"repo_id": "u/m"})]
    )
    with pytest.raises(SystemExit) as exc:
        push_to_hub.main()
    assert exc.value.code == 1
    out = json.loads(capsys.readouterr().out)
    assert "Missing required" in out["error"]

    # 3. Omitted token in HF_PUSH_CFG falls back to HF_TOKEN env var
    captured_cfg = {}

    def fake_push(cfg):
        captured_cfg.update(cfg)
        return {"success": True, "url": f"https://huggingface.co/{cfg['repo_id']}"}

    monkeypatch.setattr(push_to_hub, "push", fake_push)
    monkeypatch.setenv("HF_TOKEN", "hf_from_env")
    monkeypatch.setenv(
        "HF_PUSH_CFG", json.dumps({"repo_id": "u/m", "ckpt_dir": str(tmp_path)})
    )
    monkeypatch.setattr(sys, "argv", ["push_to_hub"])
    push_to_hub.main()
    assert captured_cfg["token"] == "hf_from_env"
    out = json.loads(capsys.readouterr().out)
    assert out["success"] is True


# ============================================================================
# 5. autotimm.flow.system_metrics regressions
# ============================================================================


def test_system_metrics_macos_memory_formula(monkeypatch):
    """macOS mem_used uses (max(0, anonymous - purgeable) + wired + occupied_by_compressor) * ps."""
    from autotimm.flow import system_metrics

    page_size = 16384
    mem_total = 32 * 1024**3
    vm_stat_out = (
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        "Pages free:                              10000.\n"
        "Pages wired down:                        50000.\n"
        "Pages purgeable:                         10000.\n"
        "Anonymous pages:                         80000.\n"
        "Pages stored in compressor:              99999.\n"
        "Pages occupied by compressor:            20000.\n"
    ).encode("utf-8")

    def fake_check_output(cmd, **kwargs):
        if cmd == ["sysctl", "-n", "hw.memsize"]:
            return f"{mem_total}\n".encode("utf-8")
        if cmd == ["vm_stat"]:
            return vm_stat_out
        if cmd == ["sysctl", "-n", "vm.pagesize"]:
            return f"{page_size}\n".encode("utf-8")
        raise FileNotFoundError("nvidia-smi not found")

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(subprocess, "check_output", fake_check_output)

    metrics = system_metrics.collect()
    expected_used = ((80000 - 10000) + 50000 + 20000) * page_size
    assert metrics["mem_total"] == mem_total
    assert metrics["mem_used"] == expected_used

    # Also verify app_mem clamps to 0 when purgeable > anonymous
    vm_stat_clamped = (
        "Pages wired down:                        1000.\n"
        "Pages purgeable:                         5000.\n"
        "Anonymous pages:                         2000.\n"
        "Pages occupied by compressor:            3000.\n"
    ).encode("utf-8")

    def fake_check_output_clamped(cmd, **kwargs):
        if cmd == ["vm_stat"]:
            return vm_stat_clamped
        return fake_check_output(cmd, **kwargs)

    monkeypatch.setattr(subprocess, "check_output", fake_check_output_clamped)
    metrics2 = system_metrics.collect()
    assert metrics2["mem_used"] == (0 + 1000 + 3000) * page_size


def test_system_metrics_nvidia_smi_na_and_stderr_devnull(monkeypatch):
    """nvidia-smi uses stderr=DEVNULL and parses [N/A] / float fields safely."""
    from autotimm.flow import system_metrics

    seen_stderr = {}
    nvidia_output = (
        "0, NVIDIA GeForce RTX 4090, 42.5, 24564, 1024.5, 65\n"
        "1, NVIDIA A100-MIG, [N/A], [N/A], [Not Supported], [N/A]\n"
    )

    def fake_check_output(cmd, **kwargs):
        if cmd and cmd[0] == "nvidia-smi":
            seen_stderr["value"] = kwargs.get("stderr")
            return nvidia_output
        raise OSError("skip other commands")

    monkeypatch.setattr(subprocess, "check_output", fake_check_output)
    metrics = system_metrics.collect()

    assert seen_stderr["value"] == subprocess.DEVNULL
    assert len(metrics["gpus"]) == 2
    assert metrics["gpus"][0] == {
        "index": 0,
        "name": "NVIDIA GeForce RTX 4090",
        "utilization": 42.5,
        "mem_total": 24564.0,
        "mem_used": 1024.5,
        "temperature": 65.0,
    }
    assert metrics["gpus"][1] == {
        "index": 1,
        "name": "NVIDIA A100-MIG",
        "utilization": 0.0,
        "mem_total": 0.0,
        "mem_used": 0.0,
        "temperature": 0.0,
    }
