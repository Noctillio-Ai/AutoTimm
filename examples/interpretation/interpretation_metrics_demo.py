"""Explanation Quality Metrics Demo.

Demonstrates how to quantitatively evaluate explanation methods using:
- Faithfulness metrics (deletion, insertion)
- Sensitivity analysis (sensitivity-n)
- Sanity checks (model parameter & data randomization)
- Localization metrics (pointing game)
- Context-managed explainers for automatic hook cleanup

Usage:
    python examples/interpretation/interpretation_metrics_demo.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from autotimm import BackboneConfig, ImageClassifier
from autotimm.interpretation import (
    ExplanationMetrics,
    GradCAM,
    GradCAMPlusPlus,
    IntegratedGradients,
)


def create_sample_image(size: int = 224) -> Image.Image:
    """Create a synthetic RGB gradient image for demonstration."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    for i in range(size):
        img[i, :, 0] = int(255 * i / size)
        img[:, i, 1] = int(255 * i / size)
    img[:, :, 2] = 128
    return Image.fromarray(img)


def _make_demo_model() -> ImageClassifier:
    model = ImageClassifier(
        backbone=BackboneConfig(model_name="resnet18", pretrained=False),
        num_classes=10,
        compile_model="auto",
    )
    model.eval()
    return model


def example_1_deletion_insertion():
    """Example 1: Faithfulness metrics (deletion & insertion)."""
    print("\n" + "=" * 60)
    print("Example 1: Faithfulness Metrics (Deletion & Insertion)")
    print("=" * 60)

    model = _make_demo_model()
    image = create_sample_image()

    with GradCAM(model, use_cuda=False) as explainer:
        metrics = ExplanationMetrics(model, explainer, use_cuda=False)

        deletion_result = metrics.deletion(image, steps=20)
        print(
            f"Deletion  AUC: {deletion_result['auc']:.3f} "
            f"(final drop: {deletion_result['final_drop']:.2%})"
        )

        insertion_result = metrics.insertion(image, steps=20)
        print(
            f"Insertion AUC: {insertion_result['auc']:.3f} "
            f"(final rise: {insertion_result['final_rise']:.2%})"
        )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(deletion_result["scores"], "b-", linewidth=2)
    ax1.set_xlabel("Deletion Steps")
    ax1.set_ylabel("Prediction Score")
    ax1.set_title("Deletion Curve (Lower = Better)")
    ax1.grid(True, alpha=0.3)

    ax2.plot(insertion_result["scores"], "g-", linewidth=2)
    ax2.set_xlabel("Insertion Steps")
    ax2.set_ylabel("Prediction Score")
    ax2.set_title("Insertion Curve (Higher = Better)")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig("metrics_faithfulness.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved faithfulness curves to: metrics_faithfulness.png")


def example_2_sensitivity():
    """Example 2: Sensitivity-n stability analysis."""
    print("\n" + "=" * 60)
    print("Example 2: Sensitivity Analysis")
    print("=" * 60)

    model = _make_demo_model()
    image = create_sample_image()

    with GradCAM(model, use_cuda=False) as explainer:
        metrics = ExplanationMetrics(model, explainer, use_cuda=False)
        sensitivity_result = metrics.sensitivity_n(
            image, n_samples=20, noise_level=0.15
        )

    print(f"Sensitivity:   {sensitivity_result['sensitivity']:.4f}")
    print(f"Std deviation: {sensitivity_result['std']:.4f}")
    print(f"Max change:    {sensitivity_result['max_change']:.4f}")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(sensitivity_result["changes"], bins=15, edgecolor="black", alpha=0.7)
    ax.axvline(
        x=sensitivity_result["sensitivity"],
        color="r",
        linestyle="--",
        label="Mean",
        linewidth=2,
    )
    ax.set_xlabel("Explanation Change")
    ax.set_ylabel("Frequency")
    ax.set_title(
        f"Sensitivity Distribution (Mean: {sensitivity_result['sensitivity']:.4f})"
    )
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig("metrics_sensitivity.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved sensitivity distribution to: metrics_sensitivity.png")


def example_3_sanity_checks():
    """Example 3: Model parameter & data randomization sanity checks."""
    print("\n" + "=" * 60)
    print("Example 3: Sanity Checks")
    print("=" * 60)

    model = _make_demo_model()
    image = create_sample_image()

    with GradCAM(model, use_cuda=False) as explainer:
        metrics = ExplanationMetrics(model, explainer, use_cuda=False)

        param_result = metrics.model_parameter_randomization_test(image)
        print(
            f"Parameter randomization: corr={param_result['correlation']:.3f}, "
            f"passes={param_result['passes']}"
        )

        data_result = metrics.data_randomization_test(image)
        corr_str = (
            f"{data_result['correlation']:.3f}"
            if not np.isnan(data_result["correlation"])
            else "N/A"
        )
        print(
            f"Data randomization:      corr={corr_str}, passes={data_result['passes']}"
        )


def example_4_pointing_game():
    """Example 4: Pointing game localization metric."""
    print("\n" + "=" * 60)
    print("Example 4: Pointing Game (Localization)")
    print("=" * 60)

    model = _make_demo_model()
    image = create_sample_image()
    bbox = [75, 75, 150, 150]

    with GradCAM(model, use_cuda=False) as explainer:
        metrics = ExplanationMetrics(model, explainer, use_cuda=False)
        result = metrics.pointing_game(image, bbox)

    print(f"Ground truth bbox: {bbox}")
    print(f"Max attention:     {result['max_location']}")
    print(f"Hit inside bbox:   {result['hit']}")


def example_5_compare_methods():
    """Example 5: Compare GradCAM, GradCAM++, and IntegratedGradients quantitatively."""
    print("\n" + "=" * 60)
    print("Example 5: Compare Explanation Methods")
    print("=" * 60)

    model = _make_demo_model()
    image = create_sample_image()

    explainer_factories = {
        "GradCAM": lambda: GradCAM(model, use_cuda=False),
        "GradCAM++": lambda: GradCAMPlusPlus(model, use_cuda=False),
        "IntegratedGradients": lambda: IntegratedGradients(
            model, baseline="black", steps=20, use_cuda=False
        ),
    }

    print(f"\n{'Method':<22} {'Del AUC':<10} {'Ins AUC':<10} {'Sensitivity':<12}")
    print("-" * 58)

    for method_name, factory in explainer_factories.items():
        with factory() as explainer:
            metrics_obj = ExplanationMetrics(model, explainer, use_cuda=False)
            deletion = metrics_obj.deletion(image, steps=10)
            insertion = metrics_obj.insertion(image, steps=10)
            sensitivity = metrics_obj.sensitivity_n(image, n_samples=8)

        print(
            f"{method_name:<22} {deletion['auc']:<10.3f} {insertion['auc']:<10.3f} "
            f"{sensitivity['sensitivity']:<12.4f}"
        )


def example_6_evaluate_all():
    """Example 6: Run the full evaluation suite with evaluate_all()."""
    print("\n" + "=" * 60)
    print("Example 6: Comprehensive Evaluation (evaluate_all)")
    print("=" * 60)

    model = _make_demo_model()
    image = create_sample_image()
    bbox = [75, 75, 150, 150]

    with GradCAM(model, use_cuda=False) as explainer:
        metrics = ExplanationMetrics(model, explainer, use_cuda=False)
        results = metrics.evaluate_all(image, bbox=bbox)

    print(f"Deletion AUC:       {results['deletion']['auc']:.3f}")
    print(f"Insertion AUC:      {results['insertion']['auc']:.3f}")
    print(f"Sensitivity-n:      {results['sensitivity']['sensitivity']:.4f}")
    print(f"Param sanity check: {results['param_randomization']['passes']}")
    print(f"Data sanity check:  {results['data_randomization']['passes']}")
    print(f"Pointing game hit:  {results['pointing_game']['hit']}")


def main():
    """Run all explanation quality metric examples."""
    print("\n" + "=" * 60)
    print("Explanation Quality Metrics Demo")
    print("=" * 60)

    example_1_deletion_insertion()
    example_2_sensitivity()
    example_3_sanity_checks()
    example_4_pointing_game()
    example_5_compare_methods()
    example_6_evaluate_all()

    print("\n" + "=" * 60)
    print("All explanation quality metric examples completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
