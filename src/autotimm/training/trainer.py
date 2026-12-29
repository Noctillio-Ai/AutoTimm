"""Convenience wrapper around pl.Trainer for autotimm tasks."""

from __future__ import annotations

import multiprocessing
import platform
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import pytorch_lightning as pl
from pytorch_lightning.tuner import Tuner

from autotimm.callbacks.json_progress import JsonProgressCallback, _emit
from autotimm.core.loggers import LoggerConfig, LoggerManager
from autotimm.core.logging import logger
from autotimm.core.utils import seed_everything


def _ensure_safe_multiprocessing() -> None:
    """Set multiprocessing start method to 'fork' on macOS if not already set.

    macOS defaults to 'spawn' which requires ``if __name__ == '__main__'``
    guards. Using 'fork' avoids this issue for dataloader workers.

    Forked workers must not use Grand Central Dispatch, which OpenCV's
    thread pool runs on macOS: once the parent has used it, a worker that
    calls ``cv2.cvtColor`` (or any parallel OpenCV op) dies with SIGSEGV.
    So whenever workers fork on macOS, OpenCV's threading is turned off;
    forked workers inherit the setting.

    On Windows, 'spawn' is the only supported start method and is already the
    default, so no action is needed.  On Linux, 'fork' is already the default.
    """
    if platform.system() == "Darwin" and sys.version_info >= (3, 8):
        try:
            multiprocessing.set_start_method("fork", force=False)
        except RuntimeError:
            # Already set — nothing to do.
            pass
        if multiprocessing.get_start_method() == "fork":
            _disable_opencv_threads()


def _disable_opencv_threads() -> None:
    """Run OpenCV single-threaded (a no-op when OpenCV isn't installed)."""
    try:
        import cv2
    except ImportError:
        return
    cv2.setNumThreads(0)


def _get_int_attr(obj: Any, attr: str) -> int | None:
    """Safely extract an integer attribute from *obj* or its ``hparams``."""
    try:
        val = getattr(obj, attr, None)
    except Exception:
        val = None
    if isinstance(val, int) and not isinstance(val, bool):
        return val

    try:
        hparams = getattr(obj, "hparams", None)
    except Exception:
        hparams = None
    if isinstance(hparams, Mapping):
        hval = hparams.get(attr)
        if isinstance(hval, int) and not isinstance(hval, bool):
            return hval
    return None


def validate_compatibility(model: Any, datamodule: Any) -> None:
    """Validate that *model* and *datamodule* have compatible settings.

    Checks performed when both sides expose integer values:
    - ``num_classes`` on *model* vs. ``num_classes`` (or ``num_labels``) on
      *datamodule*.
    - ``ignore_index`` on *model* vs. ``ignore_index`` on *datamodule*.

    Raises:
        ValueError: If any checked setting is mismatched between *model* and
            *datamodule*.
    """
    if model is None or datamodule is None:
        return

    model_num_classes = _get_int_attr(model, "num_classes")
    dm_attr = "num_classes"
    dm_num_classes = _get_int_attr(datamodule, "num_classes")
    if dm_num_classes is None:
        dm_num_classes = _get_int_attr(datamodule, "num_labels")
        if dm_num_classes is not None:
            dm_attr = "num_labels"

    if (
        model_num_classes is not None
        and dm_num_classes is not None
        and model_num_classes != dm_num_classes
    ):
        raise ValueError(
            f"Incompatible model and datamodule: model has "
            f"num_classes={model_num_classes}, but datamodule has "
            f"{dm_attr}={dm_num_classes}. "
            f"Pass num_classes={dm_num_classes} when constructing "
            f"{type(model).__name__} (or check your dataset) so they match."
        )

    model_ignore_index = _get_int_attr(model, "ignore_index")
    dm_ignore_index = _get_int_attr(datamodule, "ignore_index")
    if (
        model_ignore_index is not None
        and dm_ignore_index is not None
        and model_ignore_index != dm_ignore_index
    ):
        raise ValueError(
            f"Incompatible model and datamodule: model has "
            f"ignore_index={model_ignore_index}, but datamodule has "
            f"ignore_index={dm_ignore_index}. "
            f"Set ignore_index={dm_ignore_index} on {type(model).__name__} "
            f"(or ignore_index={model_ignore_index} on "
            f"{type(datamodule).__name__}) so they match."
        )

    # Check single-label vs multi-label classification mismatch
    model_multi_label = getattr(model, "_multi_label", None)
    dm_type_name = type(datamodule).__name__
    if model_multi_label is False and dm_type_name == "MultiLabelImageDataModule":
        raise ValueError(
            "Incompatible model and datamodule: MultiLabelImageDataModule "
            "produces multi-hot label vectors, but ImageClassifier has "
            "multi_label=False. Pass multi_label=True to ImageClassifier."
        )
    if model_multi_label is True and dm_type_name == "ImageDataModule":
        raise ValueError(
            "Incompatible model and datamodule: ImageDataModule produces "
            "single integer class labels, but ImageClassifier has "
            "multi_label=True. Use MultiLabelImageDataModule or pass "
            "multi_label=False to ImageClassifier."
        )


class _CompatibilityCheckCallback(pl.Callback):
    """Run ``validate_compatibility`` right after ``datamodule.setup('fit')``."""

    def on_fit_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        datamodule = getattr(trainer, "datamodule", None)
        if datamodule is not None:
            validate_compatibility(pl_module, datamodule)


# Checkpoint metric used when a task doesn't declare one.
_DEFAULT_CHECKPOINT_MONITOR = ("val/loss", "min")


def _checkpoint_monitor_for(model: Any) -> tuple[str, str]:
    """Metric and mode a task's best checkpoint should follow.

    Tasks that log no validation loss (detection, instance segmentation)
    declare their main metric as ``default_checkpoint_monitor``.
    """
    return getattr(model, "default_checkpoint_monitor", _DEFAULT_CHECKPOINT_MONITOR)


class _AutoTimmModelCheckpoint(pl.callbacks.ModelCheckpoint):
    """ModelCheckpoint that resolves sanitized slash-free monitor keys.

    AutoTimm replaces ``/`` with ``_`` in default checkpoint filename templates
    (e.g. ``best-{epoch}-{val_loss:.4f}`` while monitoring ``val/loss``).
    Injecting the ``_``-sanitized key into the formatting metrics dict ensures
    Lightning substitutes the actual metric value instead of ``0.0000``, without
    creating subdirectories.
    """

    def format_checkpoint_name(
        self,
        metrics: dict[str, Any],
        filename: str | None = None,
        ver: int | None = None,
        prefix: str | None = None,
    ) -> str:
        if self.monitor and "/" in self.monitor and self.monitor in metrics:
            safe_monitor = self.monitor.replace("/", "_")
            if safe_monitor not in metrics:
                metrics = {**metrics, safe_monitor: metrics[self.monitor]}
        return super().format_checkpoint_name(
            metrics, filename=filename, ver=ver, prefix=prefix
        )


def _best_checkpoint_callback(monitor: str, mode: str) -> pl.callbacks.ModelCheckpoint:
    # Replace '/' in monitor name to avoid creating subdirectories;
    # _AutoTimmModelCheckpoint maps the monitored key to safe_monitor during
    # filename formatting so the real metric value is formatted.
    safe_monitor = monitor.replace("/", "_")
    return _AutoTimmModelCheckpoint(
        monitor=monitor,
        mode=mode,
        save_top_k=1,
        filename=f"best-{{epoch}}-{{{safe_monitor}:.4f}}",
        auto_insert_metric_name=False,
    )


def _is_multi_device_or_distributed(
    devices: list[int] | str | int,
    strategy: Any,
) -> bool:
    """Return True if the trainer config uses multiple devices or a distributed strategy."""
    import torch

    if isinstance(devices, int) and devices > 1:
        return True
    if isinstance(devices, (list, tuple)) and len(devices) > 1:
        return True
    if isinstance(devices, str) and devices != "auto":
        stripped = devices.strip()
        if stripped == "-1":
            return torch.cuda.is_available() and torch.cuda.device_count() > 1
        if "," in stripped:
            parts = [p for p in stripped.split(",") if p.strip()]
            if len(parts) > 1:
                return True
        elif stripped.isdigit() and int(stripped) > 1:
            return True
    if (
        devices == "auto"
        and torch.cuda.is_available()
        and torch.cuda.device_count() > 1
    ):
        return True
    if strategy is not None and strategy != "auto":
        if isinstance(strategy, str):
            s = strategy.lower()
            if any(
                tok in s
                for tok in (
                    "ddp",
                    "deepspeed",
                    "fsdp",
                    "bagua",
                    "horovod",
                    "colossalai",
                    "xla",
                )
            ):
                return True
        else:
            from pytorch_lightning.strategies import SingleDeviceStrategy

            if not isinstance(strategy, SingleDeviceStrategy):
                return True
    return False


# Module-level flag to ensure watermark is printed only once per session
_WATERMARK_PRINTED = False


def _print_watermark() -> None:
    """Print environment watermark with package versions."""
    global _WATERMARK_PRINTED
    if _WATERMARK_PRINTED:
        return
    _WATERMARK_PRINTED = True

    try:
        from watermark import watermark

        logger.info(
            watermark(packages="torch,pytorch_lightning,timm,transformers", python=True)
        )
    except ImportError:
        # Fallback if watermark is not available
        import sys

        import torch

        logger.info(f"Python: {sys.version}")
        logger.info(f"PyTorch: {torch.__version__}")
        try:
            import pytorch_lightning

            logger.info(f"Lightning: {pytorch_lightning.__version__}")
        except Exception:
            pass
        try:
            import timm

            logger.info(f"timm: {timm.__version__}")
        except ImportError:
            pass
        try:
            import transformers

            logger.info(f"transformers: {transformers.__version__}")
        except ImportError:
            pass
    except Exception:
        # Silently ignore any errors in watermark printing
        pass


@dataclass
class TunerConfig:
    """Configuration for automatic hyperparameter tuning.

    Parameters:
        auto_lr: Whether to use the learning rate finder before training.
            If ``True``, the optimal learning rate will be found and applied.
            If ``False``, the user-specified learning rate is used.
            Default: ``True``.
        auto_batch_size: Whether to use the batch size finder before training.
            If ``True``, the optimal batch size will be found and applied.
            If ``False``, the user-specified batch size is used.
            Default: ``True``.
        lr_find_kwargs: Additional kwargs passed to ``Tuner.lr_find()``.
            Common options: ``min_lr``, ``max_lr``, ``num_training``,
            ``mode`` ("exponential" or "linear"), ``early_stop_threshold``.
            Default values are set if not provided.
        batch_size_kwargs: Additional kwargs passed to ``Tuner.scale_batch_size()``.
            Common options: ``mode`` ("power" or "binsearch"), ``steps_per_trial``,
            ``init_val``, ``max_trials``.
            Default values are set if not provided.

    Example:
        >>> # Use defaults (both auto_lr and auto_batch_size enabled)
        >>> config = TunerConfig()

        >>> # Disable auto-tuning
        >>> config = TunerConfig(auto_lr=False, auto_batch_size=False)

        >>> # Custom configuration
        >>> config = TunerConfig(
        ...     auto_lr=True,
        ...     auto_batch_size=True,
        ...     lr_find_kwargs={"min_lr": 1e-6, "max_lr": 1e-1, "num_training": 100},
        ...     batch_size_kwargs={"mode": "power", "init_val": 16},
        ... )
    """

    auto_lr: bool = True
    auto_batch_size: bool = True
    lr_find_kwargs: dict[str, Any] | None = None
    batch_size_kwargs: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        # Set sensible defaults for LR finder if not provided
        if self.lr_find_kwargs is None:
            self.lr_find_kwargs = {
                "min_lr": 1e-7,
                "max_lr": 1.0,
                "num_training": 100,
                "mode": "exponential",
                "early_stop_threshold": 4.0,
            }

        # Set sensible defaults for batch size finder if not provided
        if self.batch_size_kwargs is None:
            self.batch_size_kwargs = {
                "mode": "power",
                "steps_per_trial": 3,
                "init_val": 16,
                "max_trials": 25,
            }


class AutoTrainer(pl.Trainer):
    """A configured ``pl.Trainer`` with sensible defaults for autotimm.

    This is a convenience class that wires up the logger, checkpointing,
    and automatic hyperparameter tuning. All ``**trainer_kwargs`` are
    forwarded to ``pl.Trainer``, so any Lightning Trainer argument works.

    **Auto-tuning is enabled by default** - both learning rate and batch size
    finding are enabled unless explicitly disabled via ``tuner_config``.

    Parameters:
        max_epochs: Number of training epochs.
        accelerator: ``"auto"``, ``"gpu"``, ``"cpu"``, ``"tpu"``, etc.
        devices: Number of devices or ``"auto"``.
        precision: Training precision (``32``, ``16``, ``"bf16-mixed"``, etc.).
        logger: A ``LoggerManager`` instance, a list of ``LoggerConfig``
            objects, a pre-built Logger instance/list, or ``False`` to
            disable logging.
        tuner_config: A ``TunerConfig`` instance to configure automatic learning
            rate and/or batch size finding. If ``None``, a default ``TunerConfig()``
            is created with both auto_lr and auto_batch_size enabled.
            To disable auto-tuning completely, pass ``False``.
        checkpoint_monitor: Metric to monitor for checkpointing (e.g.,
            ``"val/accuracy"``). ``"auto"`` (default) follows the task's main
            metric: ``val/map`` for detection, the mask mAP for instance
            segmentation, ``val/loss`` otherwise. If ``None``, no automatic
            checkpoint callback is added.
        checkpoint_mode: One of ``"min"`` or ``"max"`` for checkpoint
            monitoring. Ignored when ``checkpoint_monitor="auto"``.
        callbacks: List of Lightning callbacks.
        default_root_dir: Root directory for logs and checkpoints.
        gradient_clip_val: Gradient clipping value.
        accumulate_grad_batches: Gradient accumulation steps.
        val_check_interval: How often to run validation (1.0 = every epoch).
        enable_checkpointing: Whether to save model checkpoints.
        fast_dev_run: Runs a single batch through train, val, and test to
            find bugs quickly. Can be ``True`` (1 batch), ``False`` (disabled),
            or an integer (number of batches). Useful for debugging.
        seed: Random seed for reproducibility. If ``None``, no seeding is performed.
            Default is ``42`` for reproducible results.
        deterministic: If ``True`` (default), enables deterministic algorithms in PyTorch
            for full reproducibility (may impact performance). Set to ``False`` for faster training.
        use_autotimm_seeding: If ``True``, uses AutoTimm's custom ``seed_everything()``
            function which provides comprehensive seeding with deterministic mode support.
            If ``False`` (default), uses PyTorch Lightning's built-in seeding.
        json_progress: If ``True``, appends a ``JsonProgressCallback`` that
            emits NDJSON progress events to stdout for consumption by a
            Tauri/Preact frontend.  Default ``False``.
        json_progress_every_n_steps: How often to emit ``batch_end`` events
            when ``json_progress`` is enabled.  Default ``10``.
        json_progress_log_file: Optional path to an NDJSON file where all
            progress events are also appended.  Allows the frontend to
            replay missed events after a disconnect.  Default ``None``.
        **trainer_kwargs: Any other ``pl.Trainer`` argument.

    Example:
        >>> # Default: auto-tuning enabled (both LR and batch size)
        >>> trainer = AutoTrainer(max_epochs=10)
        >>> trainer.fit(model, datamodule=data)

        >>> # Disable all auto-tuning
        >>> trainer = AutoTrainer(max_epochs=10, tuner_config=False)
        >>> trainer.fit(model, datamodule=data)

        >>> # Custom tuning configuration
        >>> trainer = AutoTrainer(
        ...     max_epochs=10,
        ...     tuner_config=TunerConfig(
        ...         auto_lr=True,
        ...         auto_batch_size=False,
        ...         lr_find_kwargs={"min_lr": 1e-6, "max_lr": 1.0},
        ...     ),
        ... )
        >>> trainer.fit(model, datamodule=data)

        >>> # Quick debugging with fast_dev_run (auto-tuning disabled automatically)
        >>> trainer = AutoTrainer(fast_dev_run=True)
        >>> trainer.fit(model, datamodule=data)  # Runs 1 batch only

        >>> # Custom seeding for reproducibility
        >>> trainer = AutoTrainer(max_epochs=10, seed=123, deterministic=True)
        >>> trainer.fit(model, datamodule=data)

        >>> # Use Lightning's built-in seeding instead of AutoTimm's
        >>> trainer = AutoTrainer(max_epochs=10, seed=42, use_autotimm_seeding=False)
        >>> trainer.fit(model, datamodule=data)

        >>> # Disable seeding completely
        >>> trainer = AutoTrainer(max_epochs=10, seed=None)
        >>> trainer.fit(model, datamodule=data)
    """

    def __init__(
        self,
        max_epochs: int = 10,
        accelerator: str = "auto",
        devices: list[int] | str | int = "auto",
        precision: str | int = 32,
        logger: (
            LoggerManager
            | list[LoggerConfig]
            | pl.loggers.Logger
            | list[pl.loggers.Logger]
            | bool
        ) = False,
        tuner_config: TunerConfig | None | bool = None,
        checkpoint_monitor: str | None = "auto",
        checkpoint_mode: str = "min",
        callbacks: list[pl.Callback] | pl.Callback | None = None,
        default_root_dir: str = ".",
        gradient_clip_val: float | None = None,
        accumulate_grad_batches: int = 1,
        val_check_interval: float = 1.0,
        enable_checkpointing: bool = True,
        fast_dev_run: bool | int = False,
        seed: int | None = None,
        deterministic: bool | Literal["warn"] = False,
        use_autotimm_seeding: bool = False,
        json_progress: bool = False,
        json_progress_every_n_steps: int = 10,
        json_progress_log_file: str | None = None,
        **trainer_kwargs: Any,
    ) -> None:
        # Print environment watermark on first AutoTrainer instantiation
        _print_watermark()

        # Store seeding params — actual seeding is deferred to fit()
        self._seed = seed
        self._deterministic = deterministic
        self._use_autotimm_seeding = use_autotimm_seeding
        self._explicit_default_root_dir = default_root_dir != "."

        if isinstance(logger, LoggerManager):
            resolved_logger = logger.loggers
        elif (
            isinstance(logger, list) and logger and isinstance(logger[0], LoggerConfig)
        ):
            manager = LoggerManager(configs=logger)
            resolved_logger = manager.loggers
        else:
            resolved_logger = logger

        # Normalize callbacks without mutating the caller's list in place.
        if callbacks is None:
            callbacks = []
        elif isinstance(callbacks, pl.Callback):
            callbacks = [callbacks]
        else:
            callbacks = list(callbacks)

        # With checkpoint_monitor="auto" the metric depends on the task, which
        # is only known in fit(); start from the default and retarget there.
        self._auto_checkpoint_cb: pl.callbacks.ModelCheckpoint | None = None
        if enable_checkpointing and checkpoint_monitor:
            has_checkpoint_cb = any(
                isinstance(cb, pl.callbacks.ModelCheckpoint) for cb in callbacks
            )
            if not has_checkpoint_cb:
                if checkpoint_monitor == "auto":
                    checkpoint_monitor, checkpoint_mode = _DEFAULT_CHECKPOINT_MONITOR
                    self._auto_checkpoint_cb = _best_checkpoint_callback(
                        checkpoint_monitor, checkpoint_mode
                    )
                    callbacks.append(self._auto_checkpoint_cb)
                else:
                    callbacks.append(
                        _best_checkpoint_callback(checkpoint_monitor, checkpoint_mode)
                    )

        # Store json_progress flag and log file for tuning event emission
        self._json_progress = json_progress
        self._json_progress_log_file = json_progress_log_file

        if json_progress:
            callbacks.append(
                JsonProgressCallback(
                    emit_every_n_steps=json_progress_every_n_steps,
                    log_file=json_progress_log_file,
                )
            )

        if not any(isinstance(cb, _CompatibilityCheckCallback) for cb in callbacks):
            callbacks.append(_CompatibilityCheckCallback())

        # Configure auto-tuning behavior
        # Disable auto-tuning during fast_dev_run or if explicitly set to False
        if fast_dev_run or tuner_config is False:
            self._tuner_config = None
        elif tuner_config is None or tuner_config is True:
            # Enable auto-tuning by default with sensible defaults.
            # Batch size finder is only useful on single-GPU CUDA runs where
            # VRAM probing is meaningful; disable it on CPU/MPS or multi-GPU/
            # distributed setups where Lightning's BatchSizeFinder is unsupported.
            import torch

            acc = accelerator.lower() if isinstance(accelerator, str) else ""
            strategy = trainer_kwargs.get("strategy", "auto")
            use_auto_batch_size = (
                acc not in ("cpu", "mps")
                and torch.cuda.is_available()
                and not _is_multi_device_or_distributed(devices, strategy)
            )
            self._tuner_config = TunerConfig(auto_batch_size=use_auto_batch_size)
        elif isinstance(tuner_config, TunerConfig):
            strategy = trainer_kwargs.get("strategy", "auto")
            if tuner_config.auto_batch_size and _is_multi_device_or_distributed(
                devices, strategy
            ):
                import dataclasses
                import warnings

                warnings.warn(
                    "TunerConfig(auto_batch_size=True) is not supported with "
                    "multi-device / distributed training strategies in PyTorch Lightning. "
                    "Disabling auto_batch_size automatically.",
                    UserWarning,
                    stacklevel=2,
                )
                self._tuner_config = dataclasses.replace(
                    tuner_config, auto_batch_size=False
                )
            else:
                self._tuner_config = tuner_config
        else:
            raise TypeError(
                f"tuner_config must be a TunerConfig, None, True, or False, "
                f"got {type(tuner_config).__name__}"
            )

        # Guard flag: Lightning's Tuner internally calls trainer.fit(), which would
        # re-enter our fit() override and trigger a recursive tuning loop. This flag
        # breaks the cycle so that the inner fit() call skips _run_tuning().
        self._is_tuning = False

        super().__init__(
            max_epochs=max_epochs,
            accelerator=accelerator,
            devices=devices,
            precision=precision,
            logger=resolved_logger,
            callbacks=callbacks,
            default_root_dir=default_root_dir,
            gradient_clip_val=gradient_clip_val,
            accumulate_grad_batches=accumulate_grad_batches,
            val_check_interval=val_check_interval,
            enable_checkpointing=enable_checkpointing,
            fast_dev_run=fast_dev_run,
            deterministic=deterministic,
            **trainer_kwargs,
        )

    def fit(
        self,
        model: pl.LightningModule,
        train_dataloaders: Any = None,
        val_dataloaders: Any = None,
        datamodule: pl.LightningDataModule | None = None,
        ckpt_path: str | None = None,
        weights_only: bool | None = None,
    ) -> None:
        """Fit the model, optionally running LR/batch size tuning first.

        If ``tuner_config`` was provided with ``auto_lr=True`` or
        ``auto_batch_size=True``, the respective tuning will run before
        training begins (skipped when resuming from ``ckpt_path``).

        Parameters:
            model: The LightningModule to train.
            train_dataloaders: Train dataloaders (if not using datamodule).
            val_dataloaders: Validation dataloaders (if not using datamodule).
            datamodule: A LightningDataModule instance.
            ckpt_path: Path to checkpoint for resuming training.
            weights_only: Passed through to ``pl.Trainer.fit`` when set.
        """
        # Ensure fork-based multiprocessing on macOS to avoid spawn guard issues
        _ensure_safe_multiprocessing()
        self._resolve_auto_checkpoint(model)

        if datamodule is not None:
            validate_compatibility(model, datamodule)
            if (
                getattr(datamodule, "balanced_sampling", False)
                and getattr(self, "world_size", 1) > 1
                and getattr(self._data_connector, "_use_distributed_sampler", True)
            ):
                import warnings

                warnings.warn(
                    "balanced_sampling=True uses a WeightedRandomSampler, which "
                    "PyTorch Lightning's DistributedSampler replaces under multi-GPU DDP "
                    "(use_distributed_sampler=True). Pass use_distributed_sampler=False "
                    "to AutoTrainer or disable balanced_sampling for DDP runs.",
                    UserWarning,
                    stacklevel=2,
                )

        # Apply seeding at the start of fit() so trainer seed is authoritative
        self._apply_seeding()

        if self._tuner_config is not None and not self._is_tuning and ckpt_path is None:
            self._is_tuning = True
            try:
                if self._json_progress and self.is_global_zero:
                    _emit(
                        {"event": "tuning_started"},
                        log_file=self._json_progress_log_file,
                    )
                self._run_tuning(model, train_dataloaders, val_dataloaders, datamodule)
                if self._json_progress and self.is_global_zero:
                    _emit(
                        {"event": "tuning_complete"},
                        log_file=self._json_progress_log_file,
                    )
            finally:
                self._is_tuning = False

        fit_kwargs: dict[str, Any] = {}
        if weights_only is not None:
            fit_kwargs["weights_only"] = weights_only

        super().fit(
            model,
            train_dataloaders=train_dataloaders,
            val_dataloaders=val_dataloaders,
            datamodule=datamodule,
            ckpt_path=ckpt_path,
            **fit_kwargs,
        )

    def test(
        self,
        model: pl.LightningModule | None = None,
        dataloaders: Any = None,
        ckpt_path: str | None = "best",
        verbose: bool = True,
        datamodule: pl.LightningDataModule | None = None,
        weights_only: bool | None = None,
    ) -> list[dict[str, float]]:
        """Test the model, logging results to configured loggers (CSV, JSONL, etc.).

        Ensures multiprocessing safety and seeding are applied before
        running the test loop. All configured loggers (CSVLogger,
        TensorBoard, etc.) and callbacks (``JsonProgressCallback``)
        remain active during testing.

        Parameters:
            model: The LightningModule to test. If ``None``, uses the
                model from the last ``fit()`` call.
            dataloaders: Test dataloaders (if not using datamodule).
            ckpt_path: Path to checkpoint to load for testing.
                Defaults to ``"best"`` (best checkpoint from training).
            verbose: Whether to print test results.
            datamodule: A LightningDataModule instance.
            weights_only: Passed through to ``pl.Trainer.test`` when set.

        Returns:
            List of dictionaries containing test metrics.
        """
        _ensure_safe_multiprocessing()
        self._apply_seeding()

        # Resolve ckpt_path="best" robustly — handles both in-process
        # (fit then test) and separate-process (CLI test after fit) scenarios.
        if ckpt_path == "best":
            ckpt_path = self._resolve_best_ckpt_path(model=model)

        test_kwargs: dict[str, Any] = {}
        if weights_only is not None:
            test_kwargs["weights_only"] = weights_only

        return super().test(
            model=model,
            dataloaders=dataloaders,
            ckpt_path=ckpt_path,
            verbose=verbose,
            datamodule=datamodule,
            **test_kwargs,
        )

    def _resolve_auto_checkpoint(self, model: Any) -> None:
        """Point an ``"auto"`` checkpoint callback at the task's main metric."""
        cb = self._auto_checkpoint_cb
        if cb is None or model is None:
            return
        monitor, mode = _checkpoint_monitor_for(model)
        # Detection/instance models with metrics=None don't log val/map or
        # val/mask_mAP_map (except YOLOXDetector which computes an internal
        # val_map). Fall back to train/loss so checkpoints are still saved.
        if (
            monitor != "val/loss"
            and hasattr(model, "val_metrics")
            and len(model.val_metrics) == 0
            and not hasattr(model, "val_map")
        ):
            import warnings

            warnings.warn(
                f"{type(model).__name__} has no validation metrics configured, "
                f"so default checkpoint monitor '{monitor}' will not be logged. "
                f"Falling back to monitoring 'train/loss' (mode='min'). Pass "
                f"metrics='default' or explicit MetricConfig to monitor '{monitor}'.",
                UserWarning,
                stacklevel=3,
            )
            monitor, mode = "train/loss", "min"
        if (cb.monitor, cb.mode) == (monitor, mode):
            return
        replacement = _best_checkpoint_callback(monitor, mode)
        self.callbacks[self.callbacks.index(cb)] = replacement
        self._auto_checkpoint_cb = replacement

    def _resolve_best_ckpt_path(
        self, model: pl.LightningModule | None = None
    ) -> str | None:
        """Resolve ``ckpt_path="best"`` to an actual file path.

        Handles four scenarios:
        1. A ``ModelCheckpoint`` callback has ``best_model_path`` populated
           (in-process fit→test) — returns ``"best"`` directly.
        2. No ``ModelCheckpoint`` with a monitor is configured — falls back
           to ``None`` (current model weights).
        3. ``model`` was explicitly passed, ``fit()`` was not run on this
           trainer (``best_model_path`` is empty), and neither
           ``ModelCheckpoint.dirpath`` nor ``default_root_dir`` was explicitly
           configured — returns ``None`` so we do not silently load a stale
           checkpoint from ``./`` or ``./checkpoints/``.
        4. A ``ModelCheckpoint`` is configured with an explicit ``dirpath`` or
           ``default_root_dir`` (separate-process CLI test after fit) —
           searches that directory on disk for ``best-*.ckpt`` files and
           returns the most recent one.
        """
        from pathlib import Path

        ckpt_cb = None
        for cb in self.callbacks or []:
            if isinstance(cb, pl.callbacks.ModelCheckpoint) and cb.monitor is not None:
                ckpt_cb = cb
                break

        if ckpt_cb is None:
            logger.warning(
                "No ModelCheckpoint configured with a monitored metric. "
                "Falling back to ckpt_path=None (current model weights) "
                'instead of ckpt_path="best".'
            )
            return None

        # In-process: fit() already set best_model_path
        if ckpt_cb.best_model_path:
            return "best"

        # Avoid silently loading an unrelated stale checkpoint from CWD when
        # testing a freshly passed model on a trainer that never ran fit() and
        # has no explicit checkpoint or root directory.
        if (
            model is not None
            and not ckpt_cb.dirpath
            and not self._explicit_default_root_dir
        ):
            logger.warning(
                'ckpt_path="best" requested on an unfitted trainer with a '
                "provided model and default root directory. Falling back to "
                "ckpt_path=None (current model weights) to avoid loading a "
                "stale checkpoint from the working directory."
            )
            return None

        # Separate-process: search for checkpoint files on disk
        ckpt_dir = Path(ckpt_cb.dirpath) if ckpt_cb.dirpath else None

        # If dirpath is not set, try the explicit root checkpoint dir
        if ckpt_dir is None:
            root = Path(self.default_root_dir)
            # Check common checkpoint locations
            for candidate in [
                root / "checkpoints",
                root,
            ]:
                if candidate.is_dir():
                    ckpts = sorted(
                        candidate.glob("best-*.ckpt"), key=lambda p: p.stat().st_mtime
                    )
                    if ckpts:
                        ckpt_dir = candidate
                        break

            # Also check logger-specific directories
            if ckpt_dir is None and self.loggers:
                for lg in self.loggers:
                    log_dir = getattr(lg, "log_dir", None)
                    if log_dir:
                        candidate = Path(log_dir) / "checkpoints"
                        if candidate.is_dir():
                            ckpts = sorted(
                                candidate.glob("best-*.ckpt"),
                                key=lambda p: p.stat().st_mtime,
                            )
                            if ckpts:
                                ckpt_dir = candidate
                                break

        if ckpt_dir and ckpt_dir.is_dir():
            ckpts = sorted(
                ckpt_dir.glob("best-*.ckpt"), key=lambda p: p.stat().st_mtime
            )
            if ckpts:
                best = str(ckpts[-1])
                logger.info(f"Found best checkpoint on disk: {best}")
                return best

        logger.warning(
            'ckpt_path="best" requested but no checkpoint file found on disk. '
            "Falling back to ckpt_path=None (current model weights)."
        )
        return None

    def _apply_seeding(self) -> None:
        """Apply seeding based on stored parameters."""
        if self._seed is not None and self._use_autotimm_seeding:
            seed_everything(self._seed, deterministic=bool(self._deterministic))
            if self._deterministic == "warn":
                import torch

                torch.use_deterministic_algorithms(True, warn_only=True)
        elif self._seed is not None:
            import pytorch_lightning as pl_seed

            pl_seed.seed_everything(self._seed, workers=True)
            if self._deterministic:
                import torch

                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
                if self._deterministic == "warn":
                    torch.use_deterministic_algorithms(True, warn_only=True)
                else:
                    torch.use_deterministic_algorithms(True)
        elif self._seed is None and self._deterministic:
            import warnings

            warnings.warn(
                "deterministic=True has no effect when seed=None. "
                "Set a seed value to enable deterministic behavior.",
                stacklevel=2,
            )

    def _remove_tuner_callbacks(self) -> None:
        """Remove BatchSizeFinder/LearningRateFinder callbacks injected by Tuner.

        In Lightning >= 2.x, Tuner methods permanently attach their callbacks
        to the trainer. Calling both scale_batch_size and lr_find sequentially
        (or calling fit() more than once) triggers a conflict. This method
        cleans them up after each tuning step.
        """
        try:
            from pytorch_lightning.callbacks import BatchSizeFinder, LearningRateFinder

            self.callbacks[:] = [
                cb
                for cb in self.callbacks
                if not isinstance(cb, (BatchSizeFinder, LearningRateFinder))
            ]
        except ImportError:
            pass

    def _run_tuning(
        self,
        model: pl.LightningModule,
        train_dataloaders: Any,
        val_dataloaders: Any,
        datamodule: pl.LightningDataModule | None,
    ) -> None:
        """Run automatic hyperparameter tuning."""
        tuner = Tuner(self)
        config = self._tuner_config

        # Run batch size finder first (if enabled)
        # This should run before LR finder since LR depends on batch size
        if config.auto_batch_size:
            logger.info("Running batch size finder...")
            try:
                result = tuner.scale_batch_size(
                    model,
                    train_dataloaders=train_dataloaders,
                    val_dataloaders=val_dataloaders,
                    datamodule=datamodule,
                    **config.batch_size_kwargs,
                )
                logger.info(f"Optimal batch size found: {result}")
            except Exception as e:
                logger.error(f"Batch size finder failed: {e}")
                logger.info("Continuing with user-specified batch size.")
            finally:
                # Remove the BatchSizeFinder callback Tuner injected so the
                # subsequent lr_find call (and any future fit() call) won't
                # see a duplicate and raise an error.
                self._remove_tuner_callbacks()

        # Run LR finder (if enabled)
        if config.auto_lr:
            logger.info("Running learning rate finder...")
            try:
                lr_finder = tuner.lr_find(
                    model,
                    train_dataloaders=train_dataloaders,
                    val_dataloaders=val_dataloaders,
                    datamodule=datamodule,
                    **config.lr_find_kwargs,
                )
                if lr_finder is not None:
                    suggested_lr = lr_finder.suggestion()
                    if suggested_lr is not None:
                        logger.info(f"Suggested learning rate: {suggested_lr:.2e}")
                        # Update model's learning rate
                        if hasattr(model, "_lr"):
                            model._lr = suggested_lr
                        elif hasattr(model, "lr"):
                            model.lr = suggested_lr
                        elif hasattr(model, "hparams") and "lr" in model.hparams:
                            model.hparams.lr = suggested_lr
                    else:
                        logger.warning("LR finder could not suggest a learning rate.")
            except Exception as e:
                logger.error(f"LR finder failed: {e}")
                logger.info("Continuing with user-specified learning rate.")
            finally:
                # Remove the LearningRateFinder callback so fit() starts clean.
                self._remove_tuner_callbacks()

    @property
    def tuner_config(self) -> TunerConfig | None:
        """Return the tuner configuration."""
        return self._tuner_config
