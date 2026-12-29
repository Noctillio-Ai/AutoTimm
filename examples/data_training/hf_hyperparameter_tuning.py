"""Hyperparameter Tuning with Optuna and HuggingFace Hub Models.

This example demonstrates automated hyperparameter optimization using Optuna:
- Basic hyperparameter search (with ``metrics="default"`` and ``val/accuracy``)
- Multi-objective optimization (accuracy + inference speed)
- Pruning unpromising trials early
- Architecture-specific search spaces (CNN vs. Vision Transformer)
- Visualization and practical HPO tips

Usage:
    python examples/data_training/hf_hyperparameter_tuning.py

Requirements:
    pip install optuna optuna-dashboard
"""

from __future__ import annotations

import time

import torch

from autotimm import (
    AutoTrainer,
    ImageClassifier,
    ImageDataModule,
)

# Optional: Optuna for hyperparameter optimization
try:
    import optuna
    from optuna.trial import Trial
    from optuna.visualization import (
        plot_optimization_history,
        plot_parallel_coordinate,
        plot_param_importances,
    )

    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False
    print("Optuna not available. Install: pip install optuna")


def example_1_basic_optuna_search():
    """Example 1: Basic hyperparameter search with Optuna."""
    if not OPTUNA_AVAILABLE:
        print("\nSkipping Optuna examples (optuna not installed)")
        return None

    print("=" * 80)
    print("Example 1: Basic Hyperparameter Search")
    print("=" * 80)

    def objective(trial: Trial) -> float:
        lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)
        batch_size = trial.suggest_categorical("batch_size", [16, 32, 64, 128])
        backbone = trial.suggest_categorical(
            "backbone",
            [
                "hf-hub:timm/resnet18.a1_in1k",
                "hf-hub:timm/resnet34.a1_in1k",
                "hf-hub:timm/mobilenetv3_small_100.lamb_in1k",
            ],
        )

        data = ImageDataModule(
            data_dir="./data",
            dataset_name="CIFAR10",
            image_size=224,
            batch_size=batch_size,
            num_workers=4,
        )

        # metrics="default" logs val/accuracy and val/f1 automatically
        model = ImageClassifier(
            backbone=backbone,
            num_classes=10,
            metrics="default",
            lr=lr,
            weight_decay=weight_decay,
            compile_model="auto",
        )

        trainer = AutoTrainer(
            max_epochs=3,
            accelerator="auto",
            enable_checkpointing=False,
            logger=False,
            tuner_config=False,
        )
        trainer.fit(model, datamodule=data)

        val_metrics = trainer.callback_metrics
        accuracy = val_metrics.get("val/accuracy", 0.0)
        return accuracy.item() if torch.is_tensor(accuracy) else float(accuracy)

    print("\nStarting hyperparameter search...")
    print("  - Searching: lr, weight_decay, batch_size, backbone")
    print("  - Objective: Maximize val/accuracy")
    print("  - Trials: 10 (increase to 50-100 in practice)")

    study = optuna.create_study(
        direction="maximize",
        study_name="hf_model_optimization",
    )
    study.optimize(objective, n_trials=10)

    print("\n" + "=" * 80)
    print("Optimization Results")
    print("=" * 80)
    print(f"\nBest trial: {study.best_trial.number}")
    print(f"Best validation accuracy: {study.best_value:.4f}")
    print("\nBest hyperparameters:")
    for key, value in study.best_params.items():
        if isinstance(value, float):
            print(f"  - {key}: {value:.6f}")
        else:
            print(f"  - {key}: {value}")

    print("\nParameter Importance (top 3):")
    try:
        importances = optuna.importance.get_param_importances(study)
        for i, (param, importance) in enumerate(list(importances.items())[:3]):
            print(f"  {i + 1}. {param}: {importance:.4f}")
    except Exception:
        print("  (Not enough trials to compute importances)")

    return study


def example_2_multi_objective_optimization():
    """Example 2: Multi-objective optimization (accuracy + inference speed)."""
    if not OPTUNA_AVAILABLE:
        return

    print("\n" + "=" * 80)
    print("Example 2: Multi-Objective Optimization")
    print("=" * 80)

    def multi_objective(trial: Trial) -> tuple[float, float]:
        backbone = trial.suggest_categorical(
            "backbone",
            [
                "hf-hub:timm/resnet18.a1_in1k",
                "hf-hub:timm/efficientnet_b0.ra_in1k",
                "hf-hub:timm/mobilenetv3_small_100.lamb_in1k",
            ],
        )
        lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)

        model = ImageClassifier(
            backbone=backbone,
            num_classes=10,
            lr=lr,
            compile_model="auto",
        )
        model.eval()

        dummy_input = torch.randn(1, 3, 224, 224)
        with torch.inference_mode():
            for _ in range(5):
                _ = model(dummy_input)
            start = time.time()
            for _ in range(25):
                _ = model(dummy_input)
            inference_time = (time.time() - start) / 25 * 1000  # ms

        # Placeholder accuracy for fast demo; replace with trainer.fit() in practice
        simulated_accuracy = 0.75 + torch.rand(1).item() * 0.2
        return simulated_accuracy, -inference_time

    study = optuna.create_study(
        directions=["maximize", "maximize"],
        study_name="accuracy_speed_tradeoff",
    )
    study.optimize(multi_objective, n_trials=10)

    print(f"\nCompleted {len(study.trials)} trials")
    print(f"Pareto-optimal solutions: {len(study.best_trials)}")
    print(f"{'Trial':<8} {'Backbone':<50} {'Accuracy':>10} {'Time (ms)':>12}")
    print("-" * 80)
    for trial in study.best_trials[:5]:
        backbone = trial.params.get("backbone", "N/A").replace("hf-hub:timm/", "")
        accuracy = trial.values[0]
        time_ms = -trial.values[1]
        print(f"{trial.number:<8} {backbone:<50} {accuracy:>10.4f} {time_ms:>12.2f}")


def example_3_pruning_unpromising_trials():
    """Example 3: Pruning unpromising trials early."""
    if not OPTUNA_AVAILABLE:
        return

    print("\n" + "=" * 80)
    print("Example 3: Pruning Unpromising Trials")
    print("=" * 80)

    def objective_with_pruning(trial: Trial) -> float:
        lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
        backbone = trial.suggest_categorical(
            "backbone",
            ["hf-hub:timm/resnet18.a1_in1k", "hf-hub:timm/resnet34.a1_in1k"],
        )
        print(f"  Trial {trial.number}: {backbone.split('/')[-1]}, lr={lr:.6f}")

        val_acc = 0.0
        for epoch in range(5):
            val_acc = 0.5 + epoch * 0.05 + torch.rand(1).item() * 0.1
            trial.report(val_acc, epoch)
            if trial.should_prune():
                print(f"    -> Pruned at epoch {epoch}")
                raise optuna.TrialPruned()

        return val_acc

    study = optuna.create_study(
        direction="maximize",
        pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=1),
    )
    study.optimize(objective_with_pruning, n_trials=10)

    pruned = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    print(f"\nCompleted: {len(completed)} | Pruned: {len(pruned)}")
    print(f"Best accuracy: {study.best_value:.4f} | Params: {study.best_params}")


def example_4_architecture_search_spaces():
    """Example 4: Architecture-specific search spaces."""
    print("\n" + "=" * 80)
    print("Example 4: Architecture-Specific Search Spaces")
    print("=" * 80)

    print(
        """
Recommended search spaces by architecture family:
  CNNs (ResNet, ConvNeXt, EfficientNet):
    - lr: 1e-4 .. 3e-3 (log), weight_decay: 1e-4 .. 1e-2, batch_size: 32/64/128
  Vision Transformers (ViT, Swin, DeiT):
    - lr: 1e-5 .. 5e-4 (log), weight_decay: 0.01 .. 0.1, batch_size: 16/32
    - Consider freeze_backbone=True for warmup epochs, then model.unfreeze_backbone()
"""
    )


def example_5_visualization():
    """Example 5: Visualizing Optuna results."""
    print("=" * 80)
    print("Example 5: Visualization & Dashboard")
    print("=" * 80)

    print(
        """
    from optuna.visualization import (
        plot_optimization_history,
        plot_param_importances,
        plot_parallel_coordinate,
    )

    plot_optimization_history(study).write_html("optimization_history.html")
    plot_param_importances(study).write_html("param_importances.html")
    plot_parallel_coordinate(study).write_html("parallel_coordinate.html")

    # Or run the live dashboard:
    # optuna-dashboard sqlite:///optuna.db
"""
    )


def main():
    """Run all Optuna hyperparameter tuning examples."""
    print("\n" + "=" * 80)
    print("Hyperparameter Tuning with Optuna & HuggingFace Hub Models")
    print("=" * 80)

    if not OPTUNA_AVAILABLE:
        print(
            "\nInstall Optuna to run live trials: pip install optuna optuna-dashboard"
        )

    for fn in (
        example_1_basic_optuna_search,
        example_2_multi_objective_optimization,
        example_3_pruning_unpromising_trials,
        example_4_architecture_search_spaces,
        example_5_visualization,
    ):
        try:
            fn()
        except Exception as exc:
            print(f"{fn.__name__} skipped: {exc}")


if __name__ == "__main__":
    main()
