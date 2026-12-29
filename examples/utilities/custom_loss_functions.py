"""Example: Using built-in, registered, and custom loss functions with AutoTimm.

This example demonstrates:
1. Exploring ``LossRegistry`` and listing built-in losses by task
2. Using built-in loss names and shorthand aliases (``"ce"``, ``"combined"``, ``"dice"``, ``"focal"``)
3. Creating and passing custom ``nn.Module`` loss instances
4. Registering custom loss classes in ``LossRegistry`` with ``register_custom_loss()``
5. Instantiating registry losses with custom hyperparameters

Usage:
    python examples/utilities/custom_loss_functions.py
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from autotimm import (
    ImageClassifier,
    ObjectDetector,
    SemanticSegmentor,
)
from autotimm.losses import (
    LossRegistry,
    get_loss_registry,
    list_available_losses,
    register_custom_loss,
)


def example_1_explore_loss_registry():
    """Example 1: Browse built-in losses via LossRegistry."""
    print("\n" + "=" * 70)
    print("Example 1: Exploring LossRegistry")
    print("=" * 70)

    registry = get_loss_registry()

    print("\nAll available losses:", list_available_losses())
    print("\nLosses organized by task:")
    for task, names in registry.get_loss_info().items():
        print(f"  {task:<16s}: {names}")

    # Built-in shorthand aliases work transparently with has_loss() and get_loss()
    for alias in ("ce", "bce", "focal", "combined"):
        print(f"  Alias {alias!r:<10s} registered: {registry.has_loss(alias)}")


def example_2_builtin_aliases_across_tasks():
    """Example 2: Use built-in loss names and aliases across tasks."""
    print("\n" + "=" * 70)
    print("Example 2: Built-in Losses and Aliases Across Tasks")
    print("=" * 70)

    # Classification with "ce" alias (resolves to cross_entropy)
    clf = ImageClassifier(
        backbone="resnet18",
        num_classes=10,
        loss_fn="ce",
        label_smoothing=0.1,
        metrics="default",
        compile_model="auto",
    )
    print(f"ImageClassifier (loss_fn='ce'):             {type(clf.criterion).__name__}")

    # Semantic segmentation with "combined" alias (resolves to combined_segmentation)
    for loss_name in ("combined", "dice", "focal_pixelwise"):
        seg = SemanticSegmentor(
            backbone="resnet18",
            num_classes=19,
            head_type="fcn",
            loss_fn=loss_name,
            compile_model="auto",
        )
        print(
            f"SemanticSegmentor (loss_fn={loss_name!r:<18s}): {type(seg.criterion).__name__}"
        )

    # Object detection with registry loss names
    det = ObjectDetector(
        backbone="resnet18",
        num_classes=80,
        cls_loss_fn="focal",
        reg_loss_fn="giou",
        compile_model="auto",
    )
    print(
        f"ObjectDetector (cls='focal', reg='giou'):  "
        f"{type(det.focal_loss).__name__} + {type(det.giou_loss).__name__}"
    )


def example_3_custom_weighted_loss():
    """Example 3: Pass a custom nn.Module loss instance for class imbalance."""
    print("\n" + "=" * 70)
    print("Example 3: Custom Weighted Loss for Imbalanced Data")
    print("=" * 70)

    class WeightedCrossEntropyLoss(nn.Module):
        """Cross-entropy with custom class weights."""

        def __init__(self, class_weights: torch.Tensor):
            super().__init__()
            self.loss_fn = nn.CrossEntropyLoss(weight=class_weights)

        def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            return self.loss_fn(logits, target)

    class_weights = torch.tensor([1.0, 2.0, 3.0, 2.5, 1.5])
    custom_loss = WeightedCrossEntropyLoss(class_weights=class_weights)

    model = ImageClassifier(
        backbone="resnet18",
        num_classes=5,
        loss_fn=custom_loss,
        metrics="default",
        compile_model="auto",
    )

    print(f"Created model with custom loss: {type(model.criterion).__name__}")
    print(f"  Class weights: {class_weights.tolist()}")


def example_4_register_custom_loss():
    """Example 4: Register a custom Focal-Tversky loss in LossRegistry."""
    print("\n" + "=" * 70)
    print("Example 4: Registering a Custom Loss in LossRegistry")
    print("=" * 70)

    class FocalTverskyLoss(nn.Module):
        """Focal Tversky loss for highly imbalanced segmentation."""

        def __init__(
            self,
            num_classes: int,
            alpha: float = 0.7,
            beta: float = 0.3,
            gamma: float = 0.75,
            ignore_index: int = 255,
        ):
            super().__init__()
            self.num_classes = num_classes
            self.alpha = alpha
            self.beta = beta
            self.gamma = gamma
            self.ignore_index = ignore_index

        def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            probs = F.softmax(logits, dim=1)
            valid_mask = (targets != self.ignore_index).unsqueeze(1).float()

            targets_oh = (
                F.one_hot(
                    targets.clamp(0, self.num_classes - 1),
                    num_classes=self.num_classes,
                )
                .permute(0, 3, 1, 2)
                .float()
            )

            probs = probs * valid_mask
            targets_oh = targets_oh * valid_mask

            tp = (probs * targets_oh).sum(dim=(2, 3))
            fp = (probs * (1 - targets_oh)).sum(dim=(2, 3))
            fn = ((1 - probs) * targets_oh).sum(dim=(2, 3))

            tversky = tp / (tp + self.alpha * fn + self.beta * fp + 1e-7)
            return torch.pow(1 - tversky, self.gamma).mean()

    # Register globally with an optional shorthand alias
    register_custom_loss("focal_tversky", FocalTverskyLoss, alias="ft")
    registry = get_loss_registry()

    print(f"Registered 'focal_tversky' (has_loss={registry.has_loss('focal_tversky')})")
    print(f"Registered alias 'ft'       (has_loss={registry.has_loss('ft')})")

    # Instantiate via registry or pass the registered name directly to a model
    ft_loss = registry.get_loss("ft", num_classes=2, alpha=0.7, beta=0.3, gamma=0.75)
    model = SemanticSegmentor(
        backbone="resnet18",
        num_classes=2,
        loss_fn=ft_loss,
        compile_model="auto",
    )
    print(f"Created SemanticSegmentor with: {type(model.criterion).__name__}")

    # You can also create an isolated LossRegistry instance if you do not want global state
    local_registry = LossRegistry()
    local_registry.register_loss("focal_tversky", FocalTverskyLoss, alias="ft")
    print(f"Isolated LossRegistry has 'ft': {local_registry.has_loss('ft')}")


def example_5_registry_loss_with_parameters():
    """Example 5: Configure built-in registry losses with custom kwargs."""
    print("\n" + "=" * 70)
    print("Example 5: Registry Losses with Custom Parameters")
    print("=" * 70)

    registry = get_loss_registry()

    dice_loss = registry.get_loss("dice", num_classes=19, smooth=2.0, ignore_index=255)
    combined_loss = registry.get_loss(
        "combined",
        num_classes=19,
        ce_weight=0.5,
        dice_weight=1.5,
        ignore_index=255,
    )

    print(f"Custom Dice loss:     {type(dice_loss).__name__}")
    print(f"Custom Combined loss: {type(combined_loss).__name__}")

    model = SemanticSegmentor(
        backbone="resnet18",
        num_classes=19,
        loss_fn=combined_loss,
        metrics="default",
        compile_model="auto",
    )
    print(f"Attached to model:    {type(model.criterion).__name__}")
    print("\nReady for training:")
    print("  trainer = AutoTrainer(max_epochs=10)")
    print("  trainer.fit(model, datamodule=data)")


def main():
    """Run all custom loss examples."""
    print("\n" + "=" * 70)
    print("LossRegistry & Custom Loss Functions with AutoTimm")
    print("=" * 70)

    example_1_explore_loss_registry()
    example_2_builtin_aliases_across_tasks()
    example_3_custom_weighted_loss()
    example_4_register_custom_loss()
    example_5_registry_loss_with_parameters()

    print("\n" + "=" * 70)
    print("Summary:")
    print("  1. List losses:    list_available_losses(task=...)")
    print("  2. Use by alias:   loss_fn='ce' or loss_fn='combined'")
    print("  3. Custom module:  loss_fn=MyCustomLoss(...)")
    print("  4. Register loss:  register_custom_loss('name', MyLoss, alias='alias')")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
