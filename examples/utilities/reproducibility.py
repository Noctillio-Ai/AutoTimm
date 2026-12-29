"""Reproducibility with AutoTimm: Comprehensive seeding examples.

This example demonstrates how to achieve reproducible training and inference
using AutoTimm's built-in seeding capabilities:
- Global seeding with ``seed_everything(seed, deterministic=True/False)``
- Toggling determinism off with ``seed_everything(..., deterministic=False)``
  to cleanly reset PyTorch's global deterministic algorithm state
- Model-level seeding and trainer-level seeding (``AutoTrainer(seed=..., deterministic=...)``)
- Choosing between PyTorch Lightning's seeding and AutoTimm's seeding

Usage:
    python examples/utilities/reproducibility.py
"""

from __future__ import annotations

import torch

from autotimm import (
    AutoTrainer,
    ImageClassifier,
    seed_everything,
)


def example_1_explicit_reproducibility():
    """Example 1: Enable deterministic reproducibility on model and trainer."""
    print("\n" + "=" * 70)
    print("Example 1: Reproducible Model and Trainer")
    print("=" * 70)

    # Pass an explicit seed and deterministic=True for full reproducibility.
    model = ImageClassifier(
        backbone="resnet18",
        num_classes=10,
        seed=42,
        deterministic=True,
        compile_model="auto",
    )

    trainer = AutoTrainer(
        max_epochs=10,
        seed=42,
        deterministic=True,
    )

    print(f"Model created: {type(model).__name__} (seed=42, deterministic=True)")
    print(f"Trainer created: {type(trainer).__name__} (seed=42, deterministic=True)")
    print("Training and initialization will be reproducible across runs.")


def example_2_toggle_determinism_reset():
    """Example 2: Toggle deterministic mode on and cleanly reset it off."""
    print("\n" + "=" * 70)
    print(
        "Example 2: Resetting Determinism with seed_everything(..., deterministic=False)"
    )
    print("=" * 70)

    # Enable strict determinism
    seed_everything(42, deterministic=True)
    det_on = torch.are_deterministic_algorithms_enabled()
    print("After seed_everything(42, deterministic=True):")
    print(f"  are_deterministic_algorithms_enabled: {det_on}")
    print(
        f"  cudnn.deterministic:                  {torch.backends.cudnn.deterministic}"
    )
    print(f"  cudnn.benchmark:                      {torch.backends.cudnn.benchmark}")

    # Calling seed_everything with deterministic=False explicitly resets global
    # deterministic algorithms and re-enables cuDNN benchmarking for speed.
    seed_everything(42, deterministic=False)
    det_off = torch.are_deterministic_algorithms_enabled()
    print("\nAfter seed_everything(42, deterministic=False):")
    print(f"  are_deterministic_algorithms_enabled: {det_off}")
    print(
        f"  cudnn.deterministic:                  {torch.backends.cudnn.deterministic}"
    )
    print(f"  cudnn.benchmark:                      {torch.backends.cudnn.benchmark}")


def example_3_faster_non_deterministic_training():
    """Example 3: Faster training with deterministic=False."""
    print("\n" + "=" * 70)
    print("Example 3: Faster Training (Non-Deterministic)")
    print("=" * 70)

    # Set deterministic=False to enable cuDNN auto-tuning for maximum throughput.
    model = ImageClassifier(
        backbone="resnet50",
        num_classes=1000,
        seed=42,
        deterministic=False,
        compile_model="auto",
    )

    trainer = AutoTrainer(
        max_epochs=100,
        seed=42,
        deterministic=False,
    )

    print(
        f"Created {type(model).__name__} and {type(trainer).__name__} with deterministic=False"
    )
    print("cuDNN benchmark mode enabled for higher throughput.")


def example_4_disable_seeding():
    """Example 4: Disable seeding completely (e.g., multi-run variance study)."""
    print("\n" + "=" * 70)
    print("Example 4: Disable Seeding")
    print("=" * 70)

    # Pass seed=None and deterministic=False to opt out of seeding without warnings.
    model = ImageClassifier(
        backbone="resnet18",
        num_classes=10,
        seed=None,
        deterministic=False,
        compile_model="auto",
    )

    trainer = AutoTrainer(
        max_epochs=10,
        seed=None,
        deterministic=False,
    )

    print(
        f"Seeding disabled on {type(model).__name__} and {type(trainer).__name__} (seed=None)."
    )


def example_5_manual_seeding_and_inference():
    """Example 5: Manual seeding and verifying reproducible inference."""
    print("\n" + "=" * 70)
    print("Example 5: Manual Seeding & Reproducible Inference")
    print("=" * 70)

    seed_everything(42, deterministic=True)
    t1 = torch.randn(5)
    seed_everything(42, deterministic=True)
    t2 = torch.randn(5)
    print(f"Manual seed_everything tensors identical: {torch.allclose(t1, t2)}")

    # Two models created with the same seed produce identical logits on the same input.
    model1 = ImageClassifier(
        backbone="resnet18",
        num_classes=10,
        seed=42,
        deterministic=True,
        compile_model=False,
    )
    model2 = ImageClassifier(
        backbone="resnet18",
        num_classes=10,
        seed=42,
        deterministic=True,
        compile_model=False,
    )

    x = torch.randn(1, 3, 224, 224)
    out1 = model1.predict(x)
    out2 = model2.predict(x)

    print(f"Model outputs identical: {torch.allclose(out1, out2, rtol=1e-5)}")
    print(f"  Output 1[:3]: {out1[0, :3].tolist()}")
    print(f"  Output 2[:3]: {out2[0, :3].tolist()}")


def example_6_trainer_seeding_options():
    """Example 6: AutoTrainer seeding modes (Lightning vs AutoTimm)."""
    print("\n" + "=" * 70)
    print("Example 6: AutoTrainer Seeding Options")
    print("=" * 70)

    # Note: AutoTrainer defers applying its seed until trainer.fit() runs.
    # Option 1: Lightning's built-in seeding (default when seed is set)
    trainer_pl = AutoTrainer(
        max_epochs=10,
        seed=42,
        deterministic=True,
        use_autotimm_seeding=False,
        tuner_config=False,
    )
    print(f"Trainer 1 (Lightning seeding): {type(trainer_pl).__name__}")

    # Option 2: AutoTimm's seed_everything() (also supports deterministic="warn" or bool)
    trainer_at = AutoTrainer(
        max_epochs=10,
        seed=42,
        deterministic="warn",
        use_autotimm_seeding=True,
        tuner_config=False,
    )
    print(
        f"Trainer 2 (AutoTimm seeding, deterministic='warn'): {type(trainer_at).__name__}"
    )


def example_7_complete_research_workflow():
    """Example 7: Complete strictly reproducible workflow."""
    print("\n" + "=" * 70)
    print("Example 7: Complete Reproducible Research Setup")
    print("=" * 70)

    seed = 42
    seed_everything(seed, deterministic=True)

    model = ImageClassifier(
        backbone="resnet18",
        num_classes=10,
        metrics="default",
        seed=seed,
        deterministic=True,
        compile_model=False,  # Disable compile for strict bitwise consistency
    )

    trainer = AutoTrainer(
        max_epochs=10,
        seed=seed,
        deterministic=True,
        precision=32,
        tuner_config=False,
        logger=False,
        enable_checkpointing=False,
        fast_dev_run=True,
    )

    print(model.summary()["formatted"])
    print(
        f"\nConfigured {type(trainer).__name__} with seed={seed}, deterministic=True, precision=32."
    )
    print("Uncomment trainer.fit(model, datamodule=data) to run training.")


def main():
    """Run all reproducibility examples."""
    print("=" * 70)
    print("AutoTimm Reproducibility Examples")
    print("=" * 70)

    example_1_explicit_reproducibility()
    example_2_toggle_determinism_reset()
    example_3_faster_non_deterministic_training()
    example_4_disable_seeding()
    example_5_manual_seeding_and_inference()
    example_6_trainer_seeding_options()
    example_7_complete_research_workflow()

    # Reset deterministic algorithms at end so downstream callers aren't affected
    seed_everything(42, deterministic=False)

    print("\n" + "=" * 70)
    print("All Reproducibility Examples Complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
