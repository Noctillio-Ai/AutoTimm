"""Progressive / gradual backbone unfreezing callback for PyTorch Lightning."""

from __future__ import annotations

import dataclasses
import re
from typing import Any

import pytorch_lightning as pl
import torch
from torch import nn

from autotimm.tasks._utils import _is_no_weight_decay

_HIER_CHILD_RE = re.compile(r"^(layers|stages)_(\d+)$")
_RESNET_CHILD_RE = re.compile(r"^layer(\d+)$")
_DARK_CHILD_RE = re.compile(r"^dark(\d+)$")


@dataclasses.dataclass
class _BackboneGroup:
    """An ordered backbone stage/block group with its submodules and parameters."""

    name: str
    modules: list[nn.Module]
    params: list[tuple[str, nn.Parameter]]


def _collect_module_params(
    prefix: str, module: nn.Module, seen: set[int]
) -> list[tuple[str, nn.Parameter]]:
    """Collect unique parameters from *module* in declaration order."""
    collected: list[tuple[str, nn.Parameter]] = []
    for pname, param in module.named_parameters():
        pid = id(param)
        if pid not in seen:
            seen.add(pid)
            full_name = f"{prefix}.{pname}" if prefix else pname
            collected.append((full_name, param))
    return collected


def _discover_backbone_groups(backbone: nn.Module) -> list[_BackboneGroup]:
    """Discover ordered backbone groups from shallowest (stem) to deepest (top block).

    Supports:
    - ViT / DeiT / EVA / DINOv2 / BEiT / EfficientNet (``blocks`` container)
    - Swin / ConvNeXt / PVT / MaxViT (``layers``/``stages`` with ``.blocks``
      and ``features_only=True`` ``layers_0``/``stages_0`` variants)
    - ResNet-family (``layer1..N``)
    - CSPDarknet (``stem``, ``dark2..5``)
    - Generic ``named_children()`` fallback
    """
    raw = getattr(backbone, "_orig_mod", backbone)
    children = list(raw.named_children())
    child_names = [name for name, _ in children]
    seen_param_ids: set[int] = set()

    # Collect direct (non-child) parameters on the backbone root (e.g., cls_token, pos_embed)
    direct_params: list[tuple[str, nn.Parameter]] = []
    for pname, param in raw.named_parameters(recurse=False):
        seen_param_ids.add(id(param))
        direct_params.append((pname, param))

    groups: list[_BackboneGroup] = []

    def _split_hierarchical_stages(
        stage_entries: list[tuple[str, nn.Module]],
        leading: list[tuple[str, nn.Module]],
        trailing: list[tuple[str, nn.Module]],
    ) -> list[_BackboneGroup]:
        res: list[_BackboneGroup] = []
        stem_mods = [m for _, m in leading]
        stem_params = list(direct_params)
        for cname, cmod in leading:
            stem_params.extend(_collect_module_params(cname, cmod, seen_param_ids))
        if stem_mods or stem_params:
            res.append(_BackboneGroup("stem", stem_mods, stem_params))

        for s_name, stage_mod in stage_entries:
            blocks = getattr(stage_mod, "blocks", None)
            if isinstance(blocks, (nn.Sequential, nn.ModuleList)) and len(blocks) > 0:
                # Non-block submodules of the stage (e.g., downsample) attach to blocks[0]
                extra_mods = [
                    cmod
                    for cname, cmod in stage_mod.named_children()
                    if cname != "blocks"
                ]
                extra_params: list[tuple[str, nn.Parameter]] = []
                for pname, p in stage_mod.named_parameters(recurse=False):
                    if id(p) not in seen_param_ids:
                        seen_param_ids.add(id(p))
                        extra_params.append((f"{s_name}.{pname}", p))
                for cname, cmod in stage_mod.named_children():
                    if cname != "blocks":
                        extra_params.extend(
                            _collect_module_params(
                                f"{s_name}.{cname}", cmod, seen_param_ids
                            )
                        )
                for b_idx, blk in enumerate(blocks):
                    b_mods = [blk]
                    b_params = _collect_module_params(
                        f"{s_name}.blocks.{b_idx}", blk, seen_param_ids
                    )
                    if b_idx == 0:
                        b_mods = extra_mods + b_mods
                        b_params = extra_params + b_params
                    res.append(
                        _BackboneGroup(f"{s_name}.blocks.{b_idx}", b_mods, b_params)
                    )
            else:
                s_params = _collect_module_params(s_name, stage_mod, seen_param_ids)
                res.append(_BackboneGroup(s_name, [stage_mod], s_params))

        if trailing:
            trail_mods = [m for _, m in trailing]
            trail_params: list[tuple[str, nn.Parameter]] = []
            for cname, cmod in trailing:
                trail_params.extend(_collect_module_params(cname, cmod, seen_param_ids))
            if res:
                res[-1].modules.extend(trail_mods)
                res[-1].params.extend(trail_params)
            else:
                res.append(_BackboneGroup("tail", trail_mods, trail_params))

        return res

    # Strategy 1a: Hierarchical container `layers` or `stages`
    hier_container_name: str | None = None
    for candidate in ("layers", "stages"):
        if candidate in child_names:
            mod = getattr(raw, candidate)
            if isinstance(mod, (nn.Sequential, nn.ModuleList)) and len(mod) > 0:
                hier_container_name = candidate
                break

    if hier_container_name is not None:
        idx = child_names.index(hier_container_name)
        leading = children[:idx]
        trailing = children[idx + 1 :]
        container = getattr(raw, hier_container_name)
        stage_entries = [
            (f"{hier_container_name}.{i}", s_mod) for i, s_mod in enumerate(container)
        ]
        groups = _split_hierarchical_stages(stage_entries, leading, trailing)

    # Strategy 1b: features_only=True flattened hierarchical stages (`layers_0`, `stages_0`, ...)
    if not groups:
        hier_child_indices = [
            (i, int(m.group(2)), children[i])
            for i, (cname, _) in enumerate(children)
            if (m := _HIER_CHILD_RE.match(cname)) is not None
        ]
        if hier_child_indices:
            first_pos = hier_child_indices[0][0]
            last_pos = hier_child_indices[-1][0]
            leading = children[:first_pos]
            trailing = children[last_pos + 1 :]
            stage_entries = [
                entry for _, _, entry in sorted(hier_child_indices, key=lambda x: x[1])
            ]
            groups = _split_hierarchical_stages(stage_entries, leading, trailing)

    # Strategy 2: Flat `blocks` container (ViT, DeiT, EVA, DINOv2, BEiT, EfficientNet)
    if not groups and "blocks" in child_names:
        blocks_mod = getattr(raw, "blocks")
        if isinstance(blocks_mod, (nn.Sequential, nn.ModuleList)) and len(blocks_mod) > 0:
            idx = child_names.index("blocks")
            leading = children[:idx]
            trailing = children[idx + 1 :]

            stem_mods = [m for _, m in leading]
            stem_params = list(direct_params)
            for cname, cmod in leading:
                stem_params.extend(_collect_module_params(cname, cmod, seen_param_ids))
            if stem_mods or stem_params:
                groups.append(_BackboneGroup("stem", stem_mods, stem_params))

            for b_idx, blk in enumerate(blocks_mod):
                b_params = _collect_module_params(
                    f"blocks.{b_idx}", blk, seen_param_ids
                )
                groups.append(_BackboneGroup(f"blocks.{b_idx}", [blk], b_params))

            if trailing:
                trail_mods = [m for _, m in trailing]
                trail_params: list[tuple[str, nn.Parameter]] = []
                for cname, cmod in trailing:
                    trail_params.extend(
                        _collect_module_params(cname, cmod, seen_param_ids)
                    )
                if groups:
                    groups[-1].modules.extend(trail_mods)
                    groups[-1].params.extend(trail_params)
                else:
                    groups.append(_BackboneGroup("tail", trail_mods, trail_params))

    # Strategy 3: ResNet (`layer1..N`) or CSPDarknet (`dark2..5`)
    if not groups:
        for pattern in (_RESNET_CHILD_RE, _DARK_CHILD_RE):
            matched = [
                (i, int(m.group(1)), children[i])
                for i, (cname, _) in enumerate(children)
                if (m := pattern.match(cname)) is not None
            ]
            if matched:
                first_pos = matched[0][0]
                last_pos = matched[-1][0]
                leading = children[:first_pos]
                trailing = children[last_pos + 1 :]

                stem_mods = [m for _, m in leading]
                stem_params = list(direct_params)
                for cname, cmod in leading:
                    stem_params.extend(
                        _collect_module_params(cname, cmod, seen_param_ids)
                    )
                if stem_mods or stem_params:
                    groups.append(_BackboneGroup("stem", stem_mods, stem_params))

                for _, _, (sname, smod) in sorted(matched, key=lambda x: x[1]):
                    s_params = _collect_module_params(sname, smod, seen_param_ids)
                    groups.append(_BackboneGroup(sname, [smod], s_params))

                if trailing:
                    trail_mods = [m for _, m in trailing]
                    trail_params = []
                    for cname, cmod in trailing:
                        trail_params.extend(
                            _collect_module_params(cname, cmod, seen_param_ids)
                        )
                    if groups:
                        groups[-1].modules.extend(trail_mods)
                        groups[-1].params.extend(trail_params)
                    else:
                        groups.append(_BackboneGroup("tail", trail_mods, trail_params))
                break

    # Strategy 4: Generic named_children() fallback
    if not groups:
        pending_mods: list[nn.Module] = []
        pending_params: list[tuple[str, nn.Parameter]] = list(direct_params)
        for cname, cmod in children:
            c_params = _collect_module_params(cname, cmod, seen_param_ids)
            if c_params:
                groups.append(
                    _BackboneGroup(
                        cname, pending_mods + [cmod], pending_params + c_params
                    )
                )
                pending_mods = []
                pending_params = []
            else:
                pending_mods.append(cmod)
        if pending_mods or pending_params:
            if groups:
                groups[-1].modules.extend(pending_mods)
                groups[-1].params.extend(pending_params)
            else:
                groups.append(_BackboneGroup("backbone", pending_mods, pending_params))

    # Safety pass: guarantee every backbone parameter is covered
    stray_params: list[tuple[str, nn.Parameter]] = []
    for pname, param in raw.named_parameters():
        if id(param) not in seen_param_ids:
            seen_param_ids.add(id(param))
            stray_params.append((pname, param))
    if stray_params:
        if groups:
            groups[0].params.extend(stray_params)
        else:
            groups.append(_BackboneGroup("backbone", [raw], stray_params))

    # Filter out groups that have neither parameters nor modules
    return [g for g in groups if g.params or g.modules]


def _sync_scheduler_param_groups(
    scheduler: Any, optimizer: torch.optim.Optimizer
) -> None:
    """Keep LR scheduler internal per-group lists aligned after ``add_param_group``."""
    num_groups = len(optimizer.param_groups)

    base_lrs = getattr(scheduler, "base_lrs", None)
    if isinstance(base_lrs, list):
        while len(base_lrs) < num_groups:
            base_lrs.append(optimizer.param_groups[len(base_lrs)]["lr"])

    last_lr = getattr(scheduler, "_last_lr", None)
    if isinstance(last_lr, list):
        while len(last_lr) < num_groups:
            last_lr.append(optimizer.param_groups[len(last_lr)]["lr"])

    # timm schedulers store per-group base values in `base_values`
    base_values = getattr(scheduler, "base_values", None)
    if isinstance(base_values, list):
        while len(base_values) < num_groups:
            base_values.append(optimizer.param_groups[len(base_values)]["lr"])

    # ReduceLROnPlateau stores per-group minimum LRs in `min_lrs`
    min_lrs = getattr(scheduler, "min_lrs", None)
    if isinstance(min_lrs, list):
        default_min = min_lrs[-1] if min_lrs else 0.0
        while len(min_lrs) < num_groups:
            min_lrs.append(default_min)

    # LambdaLR / MultiplicativeLR store per-group lambdas in `lr_lambdas`
    lr_lambdas = getattr(scheduler, "lr_lambdas", None)
    if isinstance(lr_lambdas, list) and lr_lambdas:
        default_lambda = lr_lambdas[-1]
        while len(lr_lambdas) < num_groups:
            lr_lambdas.append(default_lambda)

    # SequentialLR / ChainedScheduler wrap sub-schedulers in `_schedulers`
    sub_schedulers = getattr(scheduler, "_schedulers", None)
    if isinstance(sub_schedulers, (list, tuple)):
        for sub in sub_schedulers:
            _sync_scheduler_param_groups(sub, optimizer)


class GradualUnfreezeCallback(pl.Callback):
    """Progressively unfreeze backbone layers during a single ``trainer.fit()`` run.

    Starts training with the entire backbone frozen (head-only warmup) so
    randomly initialized task heads do not destroy pretrained representations.
    Starting at ``unfreeze_epoch``, unfreezes either the entire backbone at
    once (``unfreeze_all=True``) or ``blocks_per_step`` blocks/stages at a time
    from the deepest layer backward toward the stem/embeddings every
    ``unfreeze_every_n_epochs`` epochs.

    Newly unfrozen parameters are dynamically added to the active optimizer
    with a conservative learning rate (``backbone_lr`` or
    ``current_head_lr * backbone_lr_mult``) and active LR schedulers
    (including ``CosineAnnealingLR``, ``StepLR``, ``SequentialLR``, etc.) are
    kept synchronized automatically. Still-frozen submodules remain in
    ``eval()`` mode so BatchNorm statistics and dropout stay intact.

    Args:
        unfreeze_epoch: 0-indexed epoch at which unfreezing begins (default ``5``).
            Epochs ``0 .. unfreeze_epoch - 1`` train only the task head.
        unfreeze_all: If ``True``, unfreeze the entire backbone at
            ``unfreeze_epoch``. If ``False`` (default), unfreeze progressively
            from deepest block to shallowest.
        blocks_per_step: Number of backbone blocks/stages to unfreeze per step
            when ``unfreeze_all=False`` (default ``2``).
        unfreeze_every_n_epochs: Number of epochs between unfreezing steps once
            ``current_epoch >= unfreeze_epoch`` (default ``1``).
        backbone_lr: Explicit learning rate for newly unfrozen backbone
            parameters. If ``None`` (default), uses
            ``current_optimizer_lr * backbone_lr_mult``.
        backbone_lr_mult: Multiplier applied to the current optimizer LR when
            ``backbone_lr is None`` (default ``0.1``).
        weight_decay: Weight decay for newly added 2D+ backbone parameters
            (biases and 1D norms always receive ``0.0``). If ``None`` (default),
            inherits the optimizer's default ``weight_decay``.

    Example:
        >>> from autotimm import ImageClassifier, AutoTrainer, GradualUnfreezeCallback
        >>> model = ImageClassifier(backbone="vit_small_patch16_224", num_classes=10, lr=1e-3)
        >>> callback = GradualUnfreezeCallback(
        ...     unfreeze_epoch=3,
        ...     blocks_per_step=2,
        ...     backbone_lr_mult=0.1,
        ... )
        >>> trainer = AutoTrainer(max_epochs=15, callbacks=[callback])
        >>> trainer.fit(model, datamodule=data)
    """

    def __init__(
        self,
        unfreeze_epoch: int = 5,
        unfreeze_all: bool = False,
        blocks_per_step: int = 2,
        unfreeze_every_n_epochs: int = 1,
        backbone_lr: float | None = None,
        backbone_lr_mult: float = 0.1,
        weight_decay: float | None = None,
    ) -> None:
        super().__init__()
        if unfreeze_epoch < 0:
            raise ValueError(
                f"unfreeze_epoch must be >= 0, got {unfreeze_epoch!r}."
            )
        if blocks_per_step < 1:
            raise ValueError(
                f"blocks_per_step must be >= 1, got {blocks_per_step!r}."
            )
        if unfreeze_every_n_epochs < 1:
            raise ValueError(
                f"unfreeze_every_n_epochs must be >= 1, got {unfreeze_every_n_epochs!r}."
            )
        if backbone_lr is not None and backbone_lr <= 0:
            raise ValueError(
                f"backbone_lr must be > 0, got {backbone_lr!r}."
            )
        if backbone_lr_mult <= 0:
            raise ValueError(
                f"backbone_lr_mult must be > 0, got {backbone_lr_mult!r}."
            )
        if weight_decay is not None and weight_decay < 0:
            raise ValueError(
                f"weight_decay must be >= 0, got {weight_decay!r}."
            )

        if unfreeze_all and (blocks_per_step != 2 or unfreeze_every_n_epochs != 1):
            import warnings

            warnings.warn(
                "blocks_per_step and unfreeze_every_n_epochs have no effect "
                "when unfreeze_all=True because the entire backbone is unfrozen "
                "at unfreeze_epoch.",
                UserWarning,
                stacklevel=2,
            )

        if backbone_lr is not None and backbone_lr_mult != 0.1:
            import warnings

            warnings.warn(
                f"Both backbone_lr={backbone_lr} and backbone_lr_mult="
                f"{backbone_lr_mult} were set on GradualUnfreezeCallback. "
                "backbone_lr takes precedence and backbone_lr_mult will be ignored.",
                UserWarning,
                stacklevel=2,
            )

        self.unfreeze_epoch = unfreeze_epoch
        self.unfreeze_all = unfreeze_all
        self.blocks_per_step = blocks_per_step
        self.unfreeze_every_n_epochs = unfreeze_every_n_epochs
        self.backbone_lr = backbone_lr
        self.backbone_lr_mult = backbone_lr_mult
        self.weight_decay = weight_decay

        self._frozen_groups: list[_BackboneGroup] = []
        self._unfrozen_groups: list[_BackboneGroup] = []
        self._initialized_module_id: int | None = None

    @property
    def num_frozen_groups(self) -> int:
        """Number of backbone groups currently still frozen."""
        return len(self._frozen_groups)

    @property
    def num_unfrozen_groups(self) -> int:
        """Number of backbone groups unfrozen so far."""
        return len(self._unfrozen_groups)

    def _initialize_for_module(self, pl_module: pl.LightningModule) -> None:
        backbone = getattr(pl_module, "backbone", None)
        if backbone is None:
            return

        if getattr(pl_module, "_layer_decay", None) is not None:
            import warnings

            warnings.warn(
                "GradualUnfreezeCallback freezes the entire backbone before "
                "configure_optimizers() and adds unfrozen backbone groups with "
                "a uniform backbone_lr / backbone_lr_mult, so model layer_decay="
                f"{pl_module._layer_decay} will not be applied to unfrozen "
                "backbone parameters.",
                UserWarning,
                stacklevel=2,
            )

        groups = _discover_backbone_groups(backbone)
        self._frozen_groups = list(groups)
        self._unfrozen_groups = []
        self._initialized_module_id = id(pl_module)

        # Freeze entire backbone so head-only warmup runs cleanly
        for param in backbone.parameters():
            param.requires_grad = False
        backbone.eval()
        if hasattr(pl_module, "_backbone_frozen"):
            object.__setattr__(pl_module, "_backbone_frozen", True)

    def _sync_module_modes(self) -> None:
        """Keep still-frozen submodules in eval() mode and unfrozen ones in train() mode."""
        for group in self._unfrozen_groups:
            for mod in group.modules:
                mod.train()
        for group in self._frozen_groups:
            for mod in group.modules:
                mod.eval()

    def _add_params_to_optimizers(
        self,
        trainer: pl.Trainer,
        groups: list[_BackboneGroup],
    ) -> None:
        optimizers = getattr(trainer, "optimizers", None) or []
        if not optimizers:
            return

        scheduler_configs = getattr(trainer, "lr_scheduler_configs", None) or []

        for optimizer in optimizers:
            existing_ids = {
                id(p) for pg in optimizer.param_groups for p in pg["params"]
            }

            decay_params: list[nn.Parameter] = []
            no_decay_params: list[nn.Parameter] = []
            for group in groups:
                for pname, param in group.params:
                    if not param.requires_grad or id(param) in existing_ids:
                        continue
                    existing_ids.add(id(param))
                    if _is_no_weight_decay(pname, param):
                        no_decay_params.append(param)
                    else:
                        decay_params.append(param)

            if not decay_params and not no_decay_params:
                continue

            if self.backbone_lr is not None:
                target_lr = self.backbone_lr
            else:
                base_lr = (
                    optimizer.param_groups[0]["lr"]
                    if optimizer.param_groups
                    else optimizer.defaults.get("lr", 1e-3)
                )
                target_lr = base_lr * self.backbone_lr_mult

            wd = (
                self.weight_decay
                if self.weight_decay is not None
                else optimizer.defaults.get("weight_decay", 0.0)
            )

            if wd == 0.0:
                all_new = decay_params + no_decay_params
                optimizer.add_param_group(
                    {
                        "params": all_new,
                        "lr": target_lr,
                        "initial_lr": target_lr,
                        "weight_decay": 0.0,
                    }
                )
            else:
                if decay_params:
                    optimizer.add_param_group(
                        {
                            "params": decay_params,
                            "lr": target_lr,
                            "initial_lr": target_lr,
                            "weight_decay": wd,
                        }
                    )
                if no_decay_params:
                    optimizer.add_param_group(
                        {
                            "params": no_decay_params,
                            "lr": target_lr,
                            "initial_lr": target_lr,
                            "weight_decay": 0.0,
                        }
                    )

            # Synchronize any active LR schedulers bound to this optimizer
            for cfg in scheduler_configs:
                sched = getattr(cfg, "scheduler", None)
                if sched is None:
                    continue
                sched_opt = getattr(sched, "optimizer", None)
                if sched_opt is optimizer or sched_opt is None:
                    _sync_scheduler_param_groups(sched, optimizer)

    def setup(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        stage: str,
    ) -> None:
        """Freeze the backbone before ``configure_optimizers()`` runs during fit."""
        if stage == "fit":
            self._initialize_for_module(pl_module)

    def on_fit_start(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        """Ensure backbone is initialized and frozen at fit start."""
        backbone = getattr(pl_module, "backbone", None)
        if backbone is None:
            return
        if self._initialized_module_id != id(pl_module):
            self._initialize_for_module(pl_module)
        else:
            backbone.eval()

    def on_train_epoch_start(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        """Unfreeze scheduled backbone groups and enforce train/eval modes."""
        backbone = getattr(pl_module, "backbone", None)
        if backbone is None:
            return
        if self._initialized_module_id != id(pl_module):
            self._initialize_for_module(pl_module)

        epoch = trainer.current_epoch
        should_unfreeze = (
            bool(self._frozen_groups)
            and epoch >= self.unfreeze_epoch
            and (epoch - self.unfreeze_epoch) % self.unfreeze_every_n_epochs == 0
        )

        if should_unfreeze:
            if self.unfreeze_all:
                to_unfreeze = list(reversed(self._frozen_groups))
                self._frozen_groups.clear()
            else:
                count = min(self.blocks_per_step, len(self._frozen_groups))
                to_unfreeze = [self._frozen_groups.pop() for _ in range(count)]

            for group in to_unfreeze:
                for _, param in group.params:
                    param.requires_grad = True
                self._unfrozen_groups.append(group)

            self._add_params_to_optimizers(trainer, to_unfreeze)

            if not self._frozen_groups:
                if hasattr(pl_module, "_backbone_frozen"):
                    object.__setattr__(pl_module, "_backbone_frozen", False)
                backbone.train()

        self._sync_module_modes()

    def on_validation_end(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        """Re-apply partial train/eval modes after validation returns to training."""
        if (
            self._initialized_module_id == id(pl_module)
            and getattr(pl_module, "backbone", None) is not None
            and pl_module.training
        ):
            self._sync_module_modes()
