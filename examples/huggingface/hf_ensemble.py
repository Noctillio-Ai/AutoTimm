"""Example: Model Ensemble and Knowledge Distillation with HuggingFace Hub Models.

Demonstrates:
- Simple logit-averaging ensemble across diverse HF Hub architectures
- Weighted ensemble with learnable softmax-normalized weights
- Teacher-student knowledge distillation loss (KL divergence + cross-entropy)

Usage:
    python examples/huggingface/hf_ensemble.py
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from autotimm import ImageClassifier


def create_sample_data(batch_size: int = 8, num_classes: int = 10):
    """Create synthetic image batch and integer labels for demonstration."""
    images = torch.randn(batch_size, 3, 224, 224)
    labels = torch.randint(0, num_classes, (batch_size,))
    return images, labels


class SimpleEnsemble(nn.Module):
    """Logit-averaging ensemble of multiple classifiers."""

    def __init__(self, models: list[nn.Module]):
        super().__init__()
        self.models = nn.ModuleList(models)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.inference_mode():
            predictions = [model(x) for model in self.models]
        return torch.stack(predictions).mean(dim=0)


class WeightedEnsemble(nn.Module):
    """Weighted ensemble with learnable softmax-normalized model weights."""

    def __init__(self, models: list[nn.Module]):
        super().__init__()
        self.models = nn.ModuleList(models)
        self.weights = nn.Parameter(torch.zeros(len(models)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.inference_mode():
            predictions = [model(x) for model in self.models]
        normalized_weights = F.softmax(self.weights, dim=0)
        return sum(w * pred for w, pred in zip(normalized_weights, predictions))


class DistillationLoss(nn.Module):
    """Knowledge distillation loss combining hard CE and soft KL targets."""

    def __init__(self, alpha: float = 0.7, temperature: float = 3.0):
        super().__init__()
        self.alpha = alpha
        self.temperature = temperature
        self.ce_loss = nn.CrossEntropyLoss()

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        hard_loss = self.ce_loss(student_logits, labels)
        student_soft = F.log_softmax(student_logits / self.temperature, dim=1)
        teacher_soft = F.softmax(teacher_logits / self.temperature, dim=1)
        soft_loss = F.kl_div(student_soft, teacher_soft, reduction="batchmean") * (
            self.temperature**2
        )
        return self.alpha * soft_loss + (1.0 - self.alpha) * hard_loss


def example_1_simple_ensemble():
    """Example 1: Simple averaging ensemble across diverse HF Hub backbones."""
    print("=" * 80)
    print("Example 1: Simple Averaging Ensemble")
    print("=" * 80)

    # Both "hf-hub:timm/..." and shorthand "timm/..." are accepted
    model_configs = [
        ("ResNet-18", "hf-hub:timm/resnet18.a1_in1k"),
        ("MobileNet-V3", "timm/mobilenetv3_small_100.lamb_in1k"),
        ("EfficientNet-B0", "hf-hub:timm/efficientnet_b0.ra_in1k"),
    ]

    models = []
    for name, backbone in model_configs:
        model = ImageClassifier(
            backbone=backbone, num_classes=10, compile_model="auto"
        )
        model.eval()
        n_params = sum(p.numel() for p in model.parameters())
        print(f"  {name:<18s}: {n_params:>10,} parameters")
        models.append(model)

    ensemble = SimpleEnsemble(models)
    images, _ = create_sample_data(batch_size=4)
    ensemble_logits = ensemble(images)
    probs = F.softmax(ensemble_logits[0:1], dim=1)
    print(
        f"Ensemble output shape: {tuple(ensemble_logits.shape)}, "
        f"sample 0 top class={probs.argmax(dim=1).item()} ({probs.max().item():.2%})"
    )


def example_2_weighted_ensemble():
    """Example 2: Weighted ensemble with learnable weights."""
    print("\n" + "=" * 80)
    print("Example 2: Weighted Ensemble")
    print("=" * 80)

    models = [
        ImageClassifier(
            backbone="hf-hub:timm/resnet18.a1_in1k",
            num_classes=10,
            compile_model="auto",
        ).eval(),
        ImageClassifier(
            backbone="timm/resnet34.a1_in1k",
            num_classes=10,
            compile_model="auto",
        ).eval(),
    ]

    weighted_ensemble = WeightedEnsemble(models)
    with torch.no_grad():
        weighted_ensemble.weights.copy_(torch.tensor([0.3, 0.7]))

    images, _ = create_sample_data(batch_size=4)
    logits = weighted_ensemble(images)
    weights = F.softmax(weighted_ensemble.weights, dim=0).tolist()
    print(f"Normalized weights: {[round(w, 3) for w in weights]}")
    print(f"Weighted ensemble output shape: {tuple(logits.shape)}")


def example_3_knowledge_distillation():
    """Example 3: Teacher-student knowledge distillation with HF Hub backbones."""
    print("\n" + "=" * 80)
    print("Example 3: Knowledge Distillation (Teacher -> Student)")
    print("=" * 80)

    teacher = ImageClassifier(
        backbone="hf-hub:timm/resnet50.a1_in1k",
        num_classes=10,
        compile_model="auto",
    ).eval()
    student = ImageClassifier(
        backbone="timm/mobilenetv3_small_100.lamb_in1k",
        num_classes=10,
        compile_model="auto",
    )

    teacher_params = sum(p.numel() for p in teacher.parameters())
    student_params = sum(p.numel() for p in student.parameters())
    print(
        f"Teacher: {teacher_params:,} params | Student: {student_params:,} params "
        f"({teacher_params / student_params:.1f}x compression)"
    )

    distill_loss = DistillationLoss(alpha=0.7, temperature=3.0)
    images, labels = create_sample_data(batch_size=8)

    with torch.inference_mode():
        teacher_logits = teacher(images)

    student.train()
    student_logits = student(images)
    loss = distill_loss(student_logits, teacher_logits, labels)
    print(f"Distillation loss (alpha=0.7, T=3.0): {loss.item():.4f}")


def main():
    example_1_simple_ensemble()
    example_2_weighted_ensemble()
    example_3_knowledge_distillation()


if __name__ == "__main__":
    main()
