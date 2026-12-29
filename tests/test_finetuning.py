"""Comprehensive tests for transformer fine-tuning & anti-catastrophic-forgetting features.

Covers:
1. ``freeze_backbone`` on ``YOLOXDetector``
2. Differential learning rates (``backbone_lr_mult``) across all 5 tasks
3. Layer-wise learning rate decay (``layer_decay``) across ViT, Swin, ResNet, CSPDarknet
4. Built-in LR warmup (``warmup_epochs``, ``warmup_start_factor``) across schedulers & tasks
5. Progressive / gradual unfreezing (``GradualUnfreezeCallback``) end-to-end with ``AutoTrainer``
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import pytorch_lightning as pl
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import autotimm as at
from autotimm.callbacks import GradualUnfreezeCallback
from autotimm.callbacks.gradual_unfreeze import _discover_backbone_groups
from autotimm.core.backbone import BackboneConfig, FeatureBackboneConfig
from autotimm.tasks._utils import (
    _normalize_compiled_key,
    build_param_groups,
    wrap_scheduler_with_warmup,
)
from autotimm.tasks.classification import ImageClassifier
from autotimm.tasks.instance_segmentation import InstanceSegmentor
from autotimm.tasks.object_detection import ObjectDetector
from autotimm.tasks.semantic_segmentation import SemanticSegmentor
from autotimm.tasks.yolox_detector import YOLOXDetector
from autotimm.training.trainer import AutoTrainer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _cls_bb(name: str = "resnet18") -> BackboneConfig:
    return BackboneConfig(model_name=name, pretrained=False)


def _feat_bb(name: str = "resnet18") -> FeatureBackboneConfig:
    return FeatureBackboneConfig(model_name=name, pretrained=False)


def _param_lr_and_wd_map(
    model: nn.Module, optimizer: torch.optim.Optimizer
) -> dict[str, tuple[float, float]]:
    """Map normalized parameter names to ``(lr, weight_decay)`` from optimizer groups."""
    id_to_cfg: dict[int, tuple[float, float]] = {}
    for group in optimizer.param_groups:
        lr = float(group["lr"])
        wd = float(group["weight_decay"])
        for p in group["params"]:
            assert id(p) not in id_to_cfg, "Duplicate parameter in optimizer groups"
            id_to_cfg[id(p)] = (lr, wd)

    result: dict[str, tuple[float, float]] = {}
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert id(p) in id_to_cfg, f"Trainable param missing from optimizer: {name}"
            result[_normalize_compiled_key(name)] = id_to_cfg[id(p)]
    return result


class _OrigModWrapper(nn.Module):
    """Minimal wrapper mimicking ``torch.compile``'s ``_orig_mod`` nesting."""

    def __init__(self, mod: nn.Module):
        super().__init__()
        self._orig_mod = mod

    def forward(self, *args, **kwargs):
        return self._orig_mod(*args, **kwargs)


class _TinyDataModule(pl.LightningDataModule):
    """Minimal synthetic classification DataModule for fast CPU trainer.fit tests."""

    def __init__(
        self,
        num_samples: int = 8,
        batch_size: int = 4,
        image_size: int = 32,
        num_classes: int = 3,
    ):
        super().__init__()
        torch.manual_seed(0)
        self.batch_size = batch_size
        x = torch.randn(num_samples, 3, image_size, image_size)
        y = torch.randint(0, num_classes, (num_samples,))
        self._train_ds = TensorDataset(x, y)
        self._val_ds = TensorDataset(x[:batch_size], y[:batch_size])

    def train_dataloader(self):
        return DataLoader(self._train_ds, batch_size=self.batch_size, shuffle=False)

    def val_dataloader(self):
        return DataLoader(self._val_ds, batch_size=self.batch_size, shuffle=False)


# ---------------------------------------------------------------------------
# 1. YOLOXDetector freeze_backbone
# ---------------------------------------------------------------------------


class TestYOLOXFreezeBackbone:
    def test_yolox_freeze_backbone_keeps_eval_and_blocks_updates(self):
        model = YOLOXDetector(
            model_name="yolox-nano",
            num_classes=3,
            freeze_backbone=True,
            scheduler=None,
            lr=0.1,
            compile_model=False,
            seed=None,
            deterministic=False,
        )
        assert model.freeze_backbone is True
        assert all(not p.requires_grad for p in model.backbone.parameters())
        assert any(p.requires_grad for p in model.neck.parameters())
        assert any(p.requires_grad for p in model.head.parameters())

        model.train()
        assert not model.backbone.training
        assert model.neck.training
        assert model.head.training

        opt = model.configure_optimizers()["optimizer"]
        backbone_ids = {id(p) for p in model.backbone.parameters()}
        for group in opt.param_groups:
            assert not any(id(p) in backbone_ids for p in group["params"])

        before = {k: v.clone() for k, v in model.backbone.state_dict().items()}
        batch = {
            "image": torch.randn(1, 3, 64, 64),
            "boxes": [torch.tensor([[8.0, 8.0, 48.0, 48.0]])],
            "labels": [torch.tensor([1], dtype=torch.long)],
        }
        loss = model.training_step(batch, batch_idx=0)
        loss.backward()
        opt.step()

        for k, v in model.backbone.state_dict().items():
            assert torch.equal(v, before[k]), f"Frozen backbone tensor changed: {k}"

    def test_yolox_unfreeze_and_refreeze(self):
        model = YOLOXDetector(
            model_name="yolox-nano",
            num_classes=3,
            freeze_backbone=True,
            compile_model=False,
            seed=None,
            deterministic=False,
        )
        model.train()
        assert not model.backbone.training

        model.unfreeze_backbone()
        assert model.freeze_backbone is False
        assert all(p.requires_grad for p in model.backbone.parameters())
        assert model.backbone.training

        model.freeze_backbone = True
        assert model.freeze_backbone is True
        assert all(not p.requires_grad for p in model.backbone.parameters())
        assert not model.backbone.training
        model.train()
        assert not model.backbone.training

    def test_yolox_unfrozen_by_default(self):
        model = YOLOXDetector(
            model_name="yolox-nano",
            num_classes=3,
            compile_model=False,
            seed=None,
            deterministic=False,
        )
        assert model.freeze_backbone is False
        model.train()
        assert model.backbone.training
        assert all(p.requires_grad for p in model.backbone.parameters())


# ---------------------------------------------------------------------------
# 2. Differential learning rates (backbone_lr_mult) across all 5 tasks
# ---------------------------------------------------------------------------


class TestDifferentialLR:
    @pytest.mark.parametrize(
        "factory,base_lr,mult",
        [
            (
                lambda: ImageClassifier(
                    backbone=_cls_bb("resnet18"),
                    num_classes=5,
                    lr=1e-3,
                    backbone_lr_mult=0.1,
                    scheduler=None,
                    compile_model=False,
                    seed=None,
                    deterministic=False,
                ),
                1e-3,
                0.1,
            ),
            (
                lambda: ImageClassifier(
                    backbone=_cls_bb("vit_tiny_patch16_224"),
                    num_classes=5,
                    lr=2e-3,
                    backbone_lr_mult=0.05,
                    scheduler=None,
                    compile_model=False,
                    seed=None,
                    deterministic=False,
                ),
                2e-3,
                0.05,
            ),
            (
                lambda: ObjectDetector(
                    backbone=_feat_bb("resnet18"),
                    num_classes=4,
                    lr=5e-4,
                    backbone_lr_mult=0.2,
                    scheduler=None,
                    compile_model=False,
                    seed=None,
                    deterministic=False,
                ),
                5e-4,
                0.2,
            ),
            (
                lambda: SemanticSegmentor(
                    backbone=_feat_bb("resnet18"),
                    num_classes=4,
                    head_type="fcn",
                    lr=4e-4,
                    backbone_lr_mult=0.25,
                    scheduler=None,
                    compile_model=False,
                    seed=None,
                    deterministic=False,
                ),
                4e-4,
                0.25,
            ),
            (
                lambda: InstanceSegmentor(
                    backbone=_feat_bb("resnet18"),
                    num_classes=4,
                    lr=3e-4,
                    backbone_lr_mult=0.1,
                    scheduler=None,
                    compile_model=False,
                    seed=None,
                    deterministic=False,
                ),
                3e-4,
                0.1,
            ),
            (
                lambda: YOLOXDetector(
                    model_name="yolox-nano",
                    num_classes=4,
                    lr=1e-2,
                    backbone_lr_mult=0.1,
                    scheduler=None,
                    compile_model=False,
                    seed=None,
                    deterministic=False,
                ),
                1e-2,
                0.1,
            ),
        ],
        ids=[
            "classifier-resnet",
            "classifier-vit",
            "object-detector",
            "semantic-segmentor",
            "instance-segmentor",
            "yolox-detector",
        ],
    )
    def test_backbone_lr_mult_across_all_tasks(self, factory, base_lr, mult):
        model = factory()
        opt = model.configure_optimizers()["optimizer"]
        assert len(opt.param_groups) == 2

        lr_map = _param_lr_and_wd_map(model, opt)
        backbone_lrs = {
            lr for name, (lr, _) in lr_map.items() if name.startswith("backbone.")
        }
        other_lrs = {
            lr for name, (lr, _) in lr_map.items() if not name.startswith("backbone.")
        }

        assert len(backbone_lrs) == 1
        assert len(other_lrs) == 1
        assert math.isclose(next(iter(backbone_lrs)), base_lr * mult, rel_tol=1e-9)
        assert math.isclose(next(iter(other_lrs)), base_lr, rel_tol=1e-9)

    def test_default_backbone_lr_mult_is_single_param_group(self):
        model = ImageClassifier(
            backbone=_cls_bb("resnet18"),
            num_classes=3,
            lr=1e-3,
            scheduler=None,
            compile_model=False,
            seed=None,
            deterministic=False,
        )
        raw_params = build_param_groups(model, base_lr=1e-3, weight_decay=1e-4)
        assert all(isinstance(p, nn.Parameter) for p in raw_params)
        opt = model.configure_optimizers()["optimizer"]
        assert len(opt.param_groups) == 1
        assert math.isclose(opt.param_groups[0]["lr"], 1e-3)

    def test_backbone_lr_mult_with_orig_mod_wrapper(self):
        model = ImageClassifier(
            backbone=_cls_bb("resnet18"),
            num_classes=3,
            lr=1e-3,
            backbone_lr_mult=0.1,
            scheduler=None,
            compile_model=False,
            seed=None,
            deterministic=False,
        )
        model.backbone = _OrigModWrapper(model.backbone)
        model.head = _OrigModWrapper(model.head)

        opt = model.configure_optimizers()["optimizer"]
        lr_map = _param_lr_and_wd_map(model, opt)
        for name, (lr, _) in lr_map.items():
            expected = 1e-4 if name.startswith("backbone.") else 1e-3
            assert math.isclose(lr, expected, rel_tol=1e-9), (
                f"{name}: {lr} != {expected}"
            )

    @pytest.mark.parametrize("bad_mult", [0.0, -0.1, -1.0])
    def test_invalid_backbone_lr_mult_raises(self, bad_mult):
        with pytest.raises(ValueError, match="backbone_lr_mult"):
            ImageClassifier(
                backbone=_cls_bb("resnet18"),
                num_classes=3,
                backbone_lr_mult=bad_mult,
                compile_model=False,
                seed=None,
                deterministic=False,
            )


# ---------------------------------------------------------------------------
# 3. Layer-wise Learning Rate Decay (layer_decay)
# ---------------------------------------------------------------------------


class TestLayerDecay:
    def test_vit_layer_decay_monotonic_and_weight_decay(self):
        base_lr = 1e-3
        wd = 0.05
        decay = 0.75
        model = ImageClassifier(
            backbone=_cls_bb("vit_tiny_patch16_224"),
            num_classes=5,
            lr=base_lr,
            weight_decay=wd,
            layer_decay=decay,
            scheduler=None,
            compile_model=False,
            seed=None,
            deterministic=False,
        )
        opt = model.configure_optimizers()["optimizer"]
        lr_map = _param_lr_and_wd_map(model, opt)

        # Check strictly monotonic progression:
        # patch_embed / cls_token / pos_embed < blocks.0 < blocks.1 < ... < blocks.11 <= norm < head
        embed_lr = lr_map["backbone.patch_embed.proj.weight"][0]
        assert math.isclose(lr_map["backbone.cls_token"][0], embed_lr, rel_tol=1e-9)
        assert math.isclose(lr_map["backbone.pos_embed"][0], embed_lr, rel_tol=1e-9)

        block_lrs = [
            lr_map[f"backbone.blocks.{i}.mlp.fc1.weight"][0] for i in range(12)
        ]
        norm_lr = lr_map["backbone.norm.weight"][0]
        head_lr = lr_map["head.fc.weight"][0]

        assert embed_lr < block_lrs[0]
        for i in range(len(block_lrs) - 1):
            assert block_lrs[i] < block_lrs[i + 1]
            assert math.isclose(block_lrs[i] / block_lrs[i + 1], decay, rel_tol=1e-9)
        assert math.isclose(norm_lr, block_lrs[-1], rel_tol=1e-9)
        assert block_lrs[-1] < head_lr
        assert math.isclose(head_lr, base_lr, rel_tol=1e-9)
        assert math.isclose(block_lrs[-1], base_lr * decay, rel_tol=1e-9)
        assert math.isclose(embed_lr, base_lr * (decay**13), rel_tol=1e-9)

        # Verify weight_decay=0.0 for biases, 1D norms, cls_token, pos_embed; wd for 2D+ weights
        assert lr_map["backbone.cls_token"][1] == 0.0
        assert lr_map["backbone.pos_embed"][1] == 0.0
        assert lr_map["backbone.norm.weight"][1] == 0.0
        assert lr_map["backbone.norm.bias"][1] == 0.0
        assert lr_map["backbone.blocks.0.norm1.weight"][1] == 0.0
        assert lr_map["backbone.blocks.0.mlp.fc1.bias"][1] == 0.0
        assert lr_map["backbone.blocks.0.mlp.fc1.weight"][1] == wd
        assert lr_map["head.fc.bias"][1] == 0.0
        assert lr_map["head.fc.weight"][1] == wd

    def test_swin_layer_decay_classifier_and_detector(self):
        base_lr = 1e-3
        decay = 0.8
        # Classification (layers.s.blocks.b)
        cls_model = ImageClassifier(
            backbone=_cls_bb("swin_tiny_patch4_window7_224"),
            num_classes=4,
            lr=base_lr,
            weight_decay=0.05,
            layer_decay=decay,
            scheduler=None,
            compile_model=False,
            seed=None,
            deterministic=False,
        )
        cls_opt = cls_model.configure_optimizers()["optimizer"]
        cls_map = _param_lr_and_wd_map(cls_model, cls_opt)

        chain = [
            cls_map["backbone.patch_embed.proj.weight"][0],
            cls_map["backbone.layers.0.blocks.0.mlp.fc1.weight"][0],
            cls_map["backbone.layers.0.blocks.1.mlp.fc1.weight"][0],
            cls_map["backbone.layers.1.blocks.0.mlp.fc1.weight"][0],
            cls_map["backbone.layers.1.blocks.1.mlp.fc1.weight"][0],
            cls_map["backbone.layers.2.blocks.0.mlp.fc1.weight"][0],
            cls_map["backbone.layers.2.blocks.5.mlp.fc1.weight"][0],
            cls_map["backbone.layers.3.blocks.0.mlp.fc1.weight"][0],
            cls_map["backbone.layers.3.blocks.1.mlp.fc1.weight"][0],
            cls_map["head.fc.weight"][0],
        ]
        for a, b in zip(chain, chain[1:]):
            assert a < b, f"Non-monotonic Swin LRs: {chain}"
        assert math.isclose(chain[-1], base_lr, rel_tol=1e-9)

        # Detection (features_only=True uses layers_0..layers_3)
        det_model = ObjectDetector(
            backbone=_feat_bb("swin_tiny_patch4_window7_224"),
            num_classes=4,
            lr=base_lr,
            weight_decay=0.05,
            layer_decay=decay,
            scheduler=None,
            compile_model=False,
            seed=None,
            deterministic=False,
        )
        det_opt = det_model.configure_optimizers()["optimizer"]
        det_map = _param_lr_and_wd_map(det_model, det_opt)
        det_chain = [
            det_map["backbone.patch_embed.proj.weight"][0],
            det_map["backbone.layers_0.blocks.0.mlp.fc1.weight"][0],
            det_map["backbone.layers_1.blocks.0.mlp.fc1.weight"][0],
            det_map["backbone.layers_2.blocks.0.mlp.fc1.weight"][0],
            det_map["backbone.layers_3.blocks.1.mlp.fc1.weight"][0],
        ]
        for a, b in zip(det_chain, det_chain[1:]):
            assert a < b, f"Non-monotonic Swin detector LRs: {det_chain}"
        fpn_lrs = {lr for n, (lr, _) in det_map.items() if n.startswith("fpn.")}
        assert fpn_lrs == {base_lr}

    def test_resnet_layer_decay_monotonic(self):
        base_lr = 1e-3
        decay = 0.7
        model = ImageClassifier(
            backbone=_cls_bb("resnet18"),
            num_classes=5,
            lr=base_lr,
            weight_decay=1e-4,
            layer_decay=decay,
            scheduler=None,
            compile_model=False,
            seed=None,
            deterministic=False,
        )
        opt = model.configure_optimizers()["optimizer"]
        lr_map = _param_lr_and_wd_map(model, opt)

        lrs = [
            lr_map["backbone.conv1.weight"][0],
            lr_map["backbone.layer1.0.conv1.weight"][0],
            lr_map["backbone.layer2.0.conv1.weight"][0],
            lr_map["backbone.layer3.0.conv1.weight"][0],
            lr_map["backbone.layer4.0.conv1.weight"][0],
            lr_map["head.fc.weight"][0],
        ]
        for a, b in zip(lrs, lrs[1:]):
            assert a < b
            assert math.isclose(a / b, decay, rel_tol=1e-9)
        assert math.isclose(lrs[-1], base_lr, rel_tol=1e-9)
        assert lr_map["backbone.bn1.weight"][1] == 0.0
        assert lr_map["backbone.conv1.weight"][1] == 1e-4

    def test_yolox_layer_decay_monotonic(self):
        base_lr = 1e-2
        decay = 0.75
        model = YOLOXDetector(
            model_name="yolox-nano",
            num_classes=4,
            lr=base_lr,
            weight_decay=5e-4,
            layer_decay=decay,
            scheduler=None,
            compile_model=False,
            seed=None,
            deterministic=False,
        )
        opt = model.configure_optimizers()["optimizer"]
        lr_map = _param_lr_and_wd_map(model, opt)

        stage_prefixes = [
            "backbone.stem.",
            "backbone.dark2.",
            "backbone.dark3.",
            "backbone.dark4.",
            "backbone.dark5.",
            "neck.",
        ]
        stage_lrs = []
        for pref in stage_prefixes:
            vals = {lr for n, (lr, _) in lr_map.items() if n.startswith(pref)}
            assert len(vals) == 1, f"Expected single LR for {pref}, got {vals}"
            stage_lrs.append(next(iter(vals)))

        for a, b in zip(stage_lrs, stage_lrs[1:]):
            assert a < b
            assert math.isclose(a / b, decay, rel_tol=1e-9)
        assert math.isclose(stage_lrs[-1], base_lr, rel_tol=1e-9)

    def test_layer_decay_combined_with_backbone_lr_mult_and_orig_mod(self):
        base_lr = 1e-3
        mult = 0.5
        decay = 0.8
        model = ImageClassifier(
            backbone=_cls_bb("resnet18"),
            num_classes=3,
            lr=base_lr,
            backbone_lr_mult=mult,
            layer_decay=decay,
            scheduler=None,
            compile_model=False,
            seed=None,
            deterministic=False,
        )
        model.backbone = _OrigModWrapper(model.backbone)
        opt = model.configure_optimizers()["optimizer"]
        lr_map = _param_lr_and_wd_map(model, opt)

        assert math.isclose(lr_map["head.fc.weight"][0], base_lr, rel_tol=1e-9)
        assert math.isclose(
            lr_map["backbone.layer4.0.conv1.weight"][0],
            base_lr * mult * decay,
            rel_tol=1e-9,
        )
        assert math.isclose(
            lr_map["backbone.conv1.weight"][0],
            base_lr * mult * (decay**5),
            rel_tol=1e-9,
        )

    @pytest.mark.parametrize("bad_decay", [0.0, -0.5, 1.01, 2.0])
    def test_invalid_layer_decay_raises(self, bad_decay):
        with pytest.raises(ValueError, match="layer_decay"):
            ImageClassifier(
                backbone=_cls_bb("resnet18"),
                num_classes=3,
                layer_decay=bad_decay,
                compile_model=False,
                seed=None,
                deterministic=False,
            )


# ---------------------------------------------------------------------------
# 4. Built-in LR warmup (warmup_epochs, warmup_start_factor)
# ---------------------------------------------------------------------------


class TestLRWarmup:
    def _step_lrs(self, opt, sched, n_steps: int, is_timm: bool = False) -> list[float]:
        lrs = [opt.param_groups[0]["lr"]]
        for i in range(1, n_steps + 1):
            opt.step()
            if is_timm:
                sched.step(epoch=i)
            else:
                sched.step()
            lrs.append(opt.param_groups[0]["lr"])
        return lrs

    @pytest.mark.parametrize("interval", ["step", "epoch"])
    def test_cosine_warmup_ramps_and_decays(self, interval):
        lr = 1e-3
        start_factor = 0.01
        warmup = 3
        total = 10
        model = ImageClassifier(
            backbone=_cls_bb("resnet18"),
            num_classes=3,
            lr=lr,
            scheduler="cosine",
            scheduler_kwargs={"T_max": total, "interval": interval},
            warmup_epochs=warmup,
            warmup_start_factor=start_factor,
            compile_model=False,
            seed=None,
            deterministic=False,
        )
        cfg = model.configure_optimizers()
        opt = cfg["optimizer"]
        sched = cfg["lr_scheduler"]["scheduler"]
        assert cfg["lr_scheduler"]["interval"] == interval
        assert isinstance(sched, torch.optim.lr_scheduler.SequentialLR)

        lrs = self._step_lrs(opt, sched, total)
        # Starts at lr * warmup_start_factor
        assert math.isclose(lrs[0], lr * start_factor, rel_tol=1e-6)
        # Strictly increases during warmup
        assert lrs[0] < lrs[1] < lrs[2] < lrs[3]
        # Reaches full lr at end of warmup
        assert math.isclose(lrs[warmup], lr, rel_tol=1e-6)
        # Decays smoothly after warmup to 0
        assert lrs[warmup] > lrs[warmup + 2] > lrs[total]
        assert lrs[total] < 1e-6

    def test_cosine_step_warmup_uses_trainer_steps_per_epoch(self):
        lr = 1e-3
        model = ImageClassifier(
            backbone=_cls_bb("resnet18"),
            num_classes=3,
            lr=lr,
            scheduler="cosine",
            warmup_epochs=2,
            warmup_start_factor=0.1,
            compile_model=False,
            seed=None,
            deterministic=False,
        )
        # Attach a mock trainer with 5 epochs * 4 steps/epoch = 20 total steps
        model.trainer = SimpleNamespace(estimated_stepping_batches=20, max_epochs=5)
        cfg = model.configure_optimizers()
        opt = cfg["optimizer"]
        sched = cfg["lr_scheduler"]["scheduler"]

        # warmup_steps = 2 * 4 = 8; cosine T_max = 20 - 8 = 12
        lrs = self._step_lrs(opt, sched, 20)
        assert math.isclose(lrs[0], lr * 0.1, rel_tol=1e-6)
        assert math.isclose(lrs[8], lr, rel_tol=1e-6)
        assert lrs[8] > lrs[14] > lrs[20]
        assert lrs[20] < 1e-6

    @pytest.mark.parametrize(
        "sched_name,sched_kwargs,check_decay_idx",
        [
            ("step", {"step_size": 2, "gamma": 0.5}, 5),
            ("multistep", {"milestones": [2, 4], "gamma": 0.5}, 5),
            ("exponential", {"gamma": 0.8}, 4),
        ],
    )
    def test_epoch_schedulers_with_warmup(
        self, sched_name, sched_kwargs, check_decay_idx
    ):
        lr = 1e-3
        start_factor = 0.05
        warmup = 3
        model = ImageClassifier(
            backbone=_cls_bb("resnet18"),
            num_classes=3,
            lr=lr,
            scheduler=sched_name,
            scheduler_kwargs=sched_kwargs,
            warmup_epochs=warmup,
            warmup_start_factor=start_factor,
            compile_model=False,
            seed=None,
            deterministic=False,
        )
        cfg = model.configure_optimizers()
        opt = cfg["optimizer"]
        sched = cfg["lr_scheduler"]["scheduler"]
        assert isinstance(sched, torch.optim.lr_scheduler.SequentialLR)

        lrs = self._step_lrs(opt, sched, check_decay_idx + 1)
        assert math.isclose(lrs[0], lr * start_factor, rel_tol=1e-6)
        assert lrs[0] < lrs[1] < lrs[2] < lrs[warmup]
        assert math.isclose(lrs[warmup], lr, rel_tol=1e-6)
        assert lrs[check_decay_idx] < lr

    def test_cosine_with_restarts_warmup(self):
        lr = 1e-3
        start_factor = 0.01
        warmup = 3
        model = ImageClassifier(
            backbone=_cls_bb("resnet18"),
            num_classes=3,
            lr=lr,
            scheduler="cosine_with_restarts",
            scheduler_kwargs={"t_initial": 10},
            warmup_epochs=warmup,
            warmup_start_factor=start_factor,
            compile_model=False,
            seed=None,
            deterministic=False,
        )
        cfg = model.configure_optimizers()
        opt = cfg["optimizer"]
        sched = cfg["lr_scheduler"]["scheduler"]

        # timm CosineLRScheduler handles warmup natively (not wrapped in SequentialLR)
        assert not isinstance(sched, torch.optim.lr_scheduler.SequentialLR)
        lrs = self._step_lrs(opt, sched, 8, is_timm=True)
        assert math.isclose(lrs[0], lr * start_factor, rel_tol=1e-6)
        assert lrs[0] < lrs[1] < lrs[2] < lrs[warmup]
        assert math.isclose(lrs[warmup], lr, rel_tol=1e-6)
        assert lrs[warmup] > lrs[warmup + 2] > lrs[8]

    def test_plateau_and_onecycle_not_wrapped(self):
        for sched_name in ("plateau", "onecycle"):
            model = ImageClassifier(
                backbone=_cls_bb("resnet18"),
                num_classes=3,
                lr=1e-3,
                scheduler=sched_name,
                warmup_epochs=3,
                compile_model=False,
                seed=None,
                deterministic=False,
            )
            sched = model.configure_optimizers()["lr_scheduler"]["scheduler"]
            assert not isinstance(sched, torch.optim.lr_scheduler.SequentialLR)

    def test_yolox_non_yolox_schedulers_apply_warmup(self):
        for sched_name in ("cosine", "step", "multistep", "exponential"):
            model = YOLOXDetector(
                model_name="yolox-nano",
                num_classes=3,
                lr=1e-2,
                scheduler=sched_name,
                total_epochs=10,
                warmup_epochs=3,
                warmup_start_factor=0.05,
                compile_model=False,
                seed=None,
                deterministic=False,
            )
            cfg = model.configure_optimizers()
            opt = cfg["optimizer"]
            sched = cfg["lr_scheduler"]["scheduler"]
            assert isinstance(sched, torch.optim.lr_scheduler.SequentialLR)
            assert math.isclose(opt.param_groups[0]["lr"], 1e-2 * 0.05, rel_tol=1e-6)

    @pytest.mark.parametrize(
        "task_factory",
        [
            lambda: ObjectDetector(
                backbone=_feat_bb("resnet18"),
                num_classes=3,
                lr=1e-3,
                scheduler="cosine",
                scheduler_kwargs={"T_max": 10, "interval": "epoch"},
                warmup_epochs=2,
                warmup_start_factor=0.1,
                compile_model=False,
                seed=None,
                deterministic=False,
            ),
            lambda: SemanticSegmentor(
                backbone=_feat_bb("resnet18"),
                num_classes=3,
                head_type="fcn",
                lr=1e-3,
                scheduler="step",
                warmup_epochs=2,
                warmup_start_factor=0.1,
                compile_model=False,
                seed=None,
                deterministic=False,
            ),
            lambda: InstanceSegmentor(
                backbone=_feat_bb("resnet18"),
                num_classes=3,
                lr=1e-3,
                scheduler="multistep",
                warmup_epochs=2,
                warmup_start_factor=0.1,
                compile_model=False,
                seed=None,
                deterministic=False,
            ),
        ],
        ids=["detector", "segmentor", "instance-segmentor"],
    )
    def test_warmup_across_other_tasks(self, task_factory):
        model = task_factory()
        cfg = model.configure_optimizers()
        opt = cfg["optimizer"]
        sched = cfg["lr_scheduler"]["scheduler"]
        assert isinstance(sched, torch.optim.lr_scheduler.SequentialLR)
        assert math.isclose(opt.param_groups[0]["lr"], 1e-3 * 0.1, rel_tol=1e-6)

    def test_invalid_warmup_args_raise(self):
        with pytest.raises(ValueError, match="warmup_epochs"):
            ImageClassifier(
                backbone=_cls_bb("resnet18"),
                num_classes=3,
                warmup_epochs=-1,
                compile_model=False,
                seed=None,
                deterministic=False,
            )
        for bad_factor in (0.0, -0.1, 1.5):
            with pytest.raises(ValueError, match="warmup_start_factor"):
                ImageClassifier(
                    backbone=_cls_bb("resnet18"),
                    num_classes=3,
                    warmup_epochs=2,
                    warmup_start_factor=bad_factor,
                    compile_model=False,
                    seed=None,
                    deterministic=False,
                )

    def test_wrap_scheduler_with_warmup_noop_when_zero(self):
        p = nn.Parameter(torch.randn(2, 2))
        opt = torch.optim.AdamW([p], lr=1e-3)
        base = torch.optim.lr_scheduler.StepLR(opt, step_size=2)
        assert wrap_scheduler_with_warmup(opt, base, "epoch", warmup_epochs=0) is base


# ---------------------------------------------------------------------------
# 5. GradualUnfreezeCallback
# ---------------------------------------------------------------------------


class TestGradualUnfreezeCallback:
    def test_exports_and_validation(self):
        assert at.GradualUnfreezeCallback is GradualUnfreezeCallback
        assert "GradualUnfreezeCallback" in at.__all__

        with pytest.raises(ValueError, match="unfreeze_epoch"):
            GradualUnfreezeCallback(unfreeze_epoch=-1)
        with pytest.raises(ValueError, match="blocks_per_step"):
            GradualUnfreezeCallback(blocks_per_step=0)
        with pytest.raises(ValueError, match="unfreeze_every_n_epochs"):
            GradualUnfreezeCallback(unfreeze_every_n_epochs=0)
        with pytest.raises(ValueError, match="backbone_lr"):
            GradualUnfreezeCallback(backbone_lr=0.0)
        with pytest.raises(ValueError, match="backbone_lr_mult"):
            GradualUnfreezeCallback(backbone_lr_mult=-0.1)
        with pytest.raises(ValueError, match="weight_decay"):
            GradualUnfreezeCallback(weight_decay=-1e-4)

    def test_discover_backbone_groups_coverage_across_architectures(self):
        models = [
            ImageClassifier(
                backbone=_cls_bb("vit_tiny_patch16_224"),
                num_classes=3,
                compile_model=False,
                seed=None,
                deterministic=False,
            ),
            ImageClassifier(
                backbone=_cls_bb("swin_tiny_patch4_window7_224"),
                num_classes=3,
                compile_model=False,
                seed=None,
                deterministic=False,
            ),
            ImageClassifier(
                backbone=_cls_bb("resnet18"),
                num_classes=3,
                compile_model=False,
                seed=None,
                deterministic=False,
            ),
            YOLOXDetector(
                model_name="yolox-nano",
                num_classes=3,
                compile_model=False,
                seed=None,
                deterministic=False,
            ),
        ]
        expected_min_groups = [13, 13, 5, 5]
        for model, min_groups in zip(models, expected_min_groups):
            groups = _discover_backbone_groups(model.backbone)
            assert len(groups) >= min_groups
            all_ids = {id(p) for p in model.backbone.parameters()}
            covered_ids = {id(p) for g in groups for _, p in g.params}
            assert covered_ids == all_ids

        # Also verify _orig_mod wrapper unwrapping
        wrapped = _OrigModWrapper(models[2].backbone)
        wrapped_groups = _discover_backbone_groups(wrapped)
        assert len(wrapped_groups) == 5

    def test_gradual_unfreeze_all_with_cosine_scheduler(self, tmp_path):
        model = ImageClassifier(
            backbone=_cls_bb("resnet18"),
            num_classes=3,
            lr=0.05,
            weight_decay=0.01,
            optimizer="sgd",
            scheduler="cosine",
            compile_model=False,
            seed=42,
            deterministic=False,
        )
        dm = _TinyDataModule(num_samples=8, batch_size=4, image_size=32, num_classes=3)
        cb = GradualUnfreezeCallback(
            unfreeze_epoch=2,
            unfreeze_all=True,
            backbone_lr=0.005,
        )

        # Record weight diffs & training states per epoch
        epoch_records: list[dict] = []

        class _Observer(pl.Callback):
            def on_train_epoch_start(self, trainer, pl_module):
                self._snap = {
                    "layer4": pl_module.backbone.layer4[0]
                    .conv1.weight.detach()
                    .clone(),
                    "layer1": pl_module.backbone.layer1[0]
                    .conv1.weight.detach()
                    .clone(),
                    "head": pl_module.head.fc.weight.detach().clone(),
                }
                self._backbone_training = pl_module.backbone.training

            def on_train_epoch_end(self, trainer, pl_module):
                opt = trainer.optimizers[0]
                epoch_records.append(
                    {
                        "epoch": trainer.current_epoch,
                        "backbone_training": self._backbone_training,
                        "freeze_backbone": pl_module.freeze_backbone,
                        "layer4_changed": not torch.equal(
                            pl_module.backbone.layer4[0].conv1.weight.detach(),
                            self._snap["layer4"],
                        ),
                        "layer1_changed": not torch.equal(
                            pl_module.backbone.layer1[0].conv1.weight.detach(),
                            self._snap["layer1"],
                        ),
                        "head_changed": not torch.equal(
                            pl_module.head.fc.weight.detach(),
                            self._snap["head"],
                        ),
                        "num_param_groups": len(opt.param_groups),
                        "group_lrs": [g["lr"] for g in opt.param_groups],
                    }
                )

        trainer = AutoTrainer(
            max_epochs=4,
            accelerator="cpu",
            callbacks=[cb, _Observer()],
            checkpoint_monitor=None,
            enable_checkpointing=False,
            default_root_dir=str(tmp_path),
            logger=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
        )
        trainer.fit(model, datamodule=dm)

        assert len(epoch_records) == 4
        # Epochs 0 and 1: backbone completely frozen (no weight change, eval mode)
        for ep in (0, 1):
            rec = epoch_records[ep]
            assert rec["backbone_training"] is False
            assert rec["freeze_backbone"] is True
            assert rec["layer4_changed"] is False
            assert rec["layer1_changed"] is False
            assert rec["head_changed"] is True
            assert rec["num_param_groups"] == 1

        # Epochs 2 and 3: entire backbone unfrozen and updating
        for ep in (2, 3):
            rec = epoch_records[ep]
            assert rec["backbone_training"] is True
            assert rec["freeze_backbone"] is False
            assert rec["layer4_changed"] is True
            assert rec["layer1_changed"] is True
            assert rec["head_changed"] is True
            # head + backbone_decay + backbone_no_decay
            assert rec["num_param_groups"] == 3

        assert model.freeze_backbone is False
        assert cb.num_frozen_groups == 0

    def test_gradual_unfreeze_progressive_blocks_with_step_and_warmup_schedulers(
        self, tmp_path
    ):
        """Progressive unfreezing (blocks_per_step=1) with SequentialLR(warmup + StepLR)."""
        model = ImageClassifier(
            backbone=_cls_bb("resnet18"),
            num_classes=3,
            lr=0.1,
            weight_decay=0.01,
            optimizer="sgd",
            scheduler="step",
            scheduler_kwargs={"step_size": 1, "gamma": 0.9},
            warmup_epochs=1,
            warmup_start_factor=0.5,
            compile_model=False,
            seed=42,
            deterministic=False,
        )
        dm = _TinyDataModule(num_samples=8, batch_size=4, image_size=32, num_classes=3)
        cb = GradualUnfreezeCallback(
            unfreeze_epoch=1,
            unfreeze_all=False,
            blocks_per_step=1,
            unfreeze_every_n_epochs=1,
            backbone_lr_mult=0.1,
        )

        records: list[dict] = []

        class _StageObserver(pl.Callback):
            def on_train_epoch_start(self, trainer, pl_module):
                self._snap = {
                    "layer4": pl_module.backbone.layer4[0]
                    .conv1.weight.detach()
                    .clone(),
                    "layer3": pl_module.backbone.layer3[0]
                    .conv1.weight.detach()
                    .clone(),
                    "layer2": pl_module.backbone.layer2[0]
                    .conv1.weight.detach()
                    .clone(),
                    "layer1": pl_module.backbone.layer1[0]
                    .conv1.weight.detach()
                    .clone(),
                }
                self._modes = {
                    "layer4": pl_module.backbone.layer4.training,
                    "layer3": pl_module.backbone.layer3.training,
                    "layer2": pl_module.backbone.layer2.training,
                    "layer1": pl_module.backbone.layer1.training,
                }
                opt = trainer.optimizers[0]
                self._start_lrs = [g["lr"] for g in opt.param_groups]

            def on_train_epoch_end(self, trainer, pl_module):
                records.append(
                    {
                        "epoch": trainer.current_epoch,
                        "modes": self._modes,
                        "start_lrs": self._start_lrs,
                        "changed": {
                            k: not torch.equal(
                                getattr(pl_module.backbone, k)[0].conv1.weight.detach(),
                                v,
                            )
                            for k, v in self._snap.items()
                        },
                    }
                )

        trainer = AutoTrainer(
            max_epochs=4,
            accelerator="cpu",
            callbacks=[cb, _StageObserver()],
            checkpoint_monitor=None,
            enable_checkpointing=False,
            default_root_dir=str(tmp_path),
            logger=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
        )
        trainer.fit(model, datamodule=dm)

        assert len(records) == 4
        # Epoch 0: all backbone stages frozen
        assert records[0]["modes"] == {
            "layer4": False,
            "layer3": False,
            "layer2": False,
            "layer1": False,
        }
        assert not any(records[0]["changed"].values())

        # Epoch 1: only layer4 unfrozen; layer1..3 still frozen & in eval
        assert records[1]["modes"] == {
            "layer4": True,
            "layer3": False,
            "layer2": False,
            "layer1": False,
        }
        assert records[1]["changed"]["layer4"] is True
        assert records[1]["changed"]["layer3"] is False
        assert records[1]["changed"]["layer2"] is False
        assert records[1]["changed"]["layer1"] is False
        # Newly added backbone group LR equals head_lr * backbone_lr_mult
        head_lr_e1 = records[1]["start_lrs"][0]
        assert math.isclose(records[1]["start_lrs"][-1], head_lr_e1 * 0.1, rel_tol=1e-6)

        # Epoch 2: layer4 & layer3 unfrozen; layer1..2 still frozen & in eval
        assert records[2]["modes"] == {
            "layer4": True,
            "layer3": True,
            "layer2": False,
            "layer1": False,
        }
        assert records[2]["changed"]["layer4"] is True
        assert records[2]["changed"]["layer3"] is True
        assert records[2]["changed"]["layer2"] is False
        assert records[2]["changed"]["layer1"] is False

        # Epoch 3: layer4, layer3, layer2 unfrozen; layer1 still frozen
        assert records[3]["modes"] == {
            "layer4": True,
            "layer3": True,
            "layer2": True,
            "layer1": False,
        }
        assert records[3]["changed"]["layer2"] is True
        assert records[3]["changed"]["layer1"] is False
        # Still 2 groups left frozen (layer1 and stem), so freeze_backbone stays True
        assert model.freeze_backbone is True
        assert cb.num_frozen_groups == 2

    def test_gradual_unfreeze_vit_blocks_progressive(self, tmp_path):
        """Progressive unfreezing on ViT unfreezes top transformer blocks first."""
        model = ImageClassifier(
            backbone=_cls_bb("vit_tiny_patch16_224"),
            num_classes=3,
            lr=0.05,
            optimizer="sgd",
            scheduler="cosine",
            compile_model=False,
            seed=42,
            deterministic=False,
        )
        dm = _TinyDataModule(num_samples=4, batch_size=2, image_size=224, num_classes=3)
        cb = GradualUnfreezeCallback(
            unfreeze_epoch=1,
            unfreeze_all=False,
            blocks_per_step=1,
            backbone_lr=0.01,
        )

        snapshots: list[dict] = []

        class _ViTObserver(pl.Callback):
            def on_train_epoch_start(self, trainer, pl_module):
                self._b0 = pl_module.backbone.blocks[0].mlp.fc1.weight.detach().clone()
                self._b11 = (
                    pl_module.backbone.blocks[11].mlp.fc1.weight.detach().clone()
                )
                self._b10 = (
                    pl_module.backbone.blocks[10].mlp.fc1.weight.detach().clone()
                )
                self._b0_train = pl_module.backbone.blocks[0].training
                self._b11_train = pl_module.backbone.blocks[11].training

            def on_train_epoch_end(self, trainer, pl_module):
                snapshots.append(
                    {
                        "epoch": trainer.current_epoch,
                        "b0_train": self._b0_train,
                        "b11_train": self._b11_train,
                        "b0_changed": not torch.equal(
                            pl_module.backbone.blocks[0].mlp.fc1.weight.detach(),
                            self._b0,
                        ),
                        "b10_changed": not torch.equal(
                            pl_module.backbone.blocks[10].mlp.fc1.weight.detach(),
                            self._b10,
                        ),
                        "b11_changed": not torch.equal(
                            pl_module.backbone.blocks[11].mlp.fc1.weight.detach(),
                            self._b11,
                        ),
                    }
                )

        trainer = AutoTrainer(
            max_epochs=3,
            accelerator="cpu",
            callbacks=[cb, _ViTObserver()],
            checkpoint_monitor=None,
            enable_checkpointing=False,
            default_root_dir=str(tmp_path),
            logger=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
        )
        trainer.fit(model, datamodule=dm)

        # Epoch 0: all frozen
        assert snapshots[0]["b0_train"] is False
        assert snapshots[0]["b11_train"] is False
        assert snapshots[0]["b0_changed"] is False
        assert snapshots[0]["b11_changed"] is False

        # Epoch 1: block 11 unfrozen & updated; blocks 0 and 10 still frozen
        assert snapshots[1]["b11_train"] is True
        assert snapshots[1]["b0_train"] is False
        assert snapshots[1]["b11_changed"] is True
        assert snapshots[1]["b10_changed"] is False
        assert snapshots[1]["b0_changed"] is False

        # Epoch 2: block 10 also unfrozen & updated; block 0 still frozen
        assert snapshots[2]["b11_changed"] is True
        assert snapshots[2]["b10_changed"] is True
        assert snapshots[2]["b0_changed"] is False
        assert snapshots[2]["b0_train"] is False
