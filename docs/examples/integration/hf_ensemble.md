---
description: Runnable AutoTimm examples for ensembling multiple HuggingFace Hub vision models and applying knowledge distillation.
---

# Model Ensemble & Knowledge Distillation

**Script:** [`examples/huggingface/hf_ensemble.py`](https://github.com/Noctillio-Ai/AutoTimm/blob/main/examples/huggingface/hf_ensemble.py)

Combine diverse HuggingFace Hub backbones into simple or learned-weight ensembles, and compress high-capacity teacher models into compact student models via knowledge distillation.

## Ensemble & Distillation Architecture

```mermaid
graph TD
    A[Diverse HF Hub Backbones] --> A1[ResNet-18]
    A --> A2[MobileNet-V3]
    A --> A3[EfficientNet-B0]
    A1 --> B["Simple or Softmax-Weighted Logit Average"]
    A2 --> B
    A3 --> B
    B --> C[Ensemble Prediction]
    C -."Soft Targets (T=3.0)".-> E["DistillationLoss (KL + CE)"]
    F[Compact Student Model] --> E

    style A fill:#2196F3,stroke:#1976D2
    style B fill:#1976D2,stroke:#1565C0
    style E fill:#2196F3,stroke:#1976D2
    style F fill:#1976D2,stroke:#1565C0
```

## Ensemble Methods

Both `"hf-hub:timm/..."` and shorthand `"timm/..."` backbones work seamlessly with `compile_model="auto"`:

```python
import torch
import torch.nn.functional as F
from torch import nn

from autotimm import ImageClassifier


class SimpleEnsemble(nn.Module):
    """Logit-averaging ensemble of multiple classifiers."""

    def __init__(self, models: list[nn.Module]):
        super().__init__()
        self.models = nn.ModuleList(models)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.inference_mode():
            preds = [model(x) for model in self.models]
        return torch.stack(preds).mean(dim=0)


class WeightedEnsemble(nn.Module):
    """Weighted ensemble with learnable softmax-normalized weights."""

    def __init__(self, models: list[nn.Module]):
        super().__init__()
        self.models = nn.ModuleList(models)
        self.weights = nn.Parameter(torch.zeros(len(models)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.inference_mode():
            preds = [model(x) for model in self.models]
        norm_weights = F.softmax(self.weights, dim=0)
        return sum(w * pred for w, pred in zip(norm_weights, preds))


models = [
    ImageClassifier(backbone="hf-hub:timm/resnet18.a1_in1k", num_classes=10, compile_model="auto").eval(),
    ImageClassifier(backbone="timm/mobilenetv3_small_100.lamb_in1k", num_classes=10, compile_model="auto").eval(),
    ImageClassifier(backbone="hf-hub:timm/efficientnet_b0.ra_in1k", num_classes=10, compile_model="auto").eval(),
]

ensemble = SimpleEnsemble(models)
logits = ensemble(torch.randn(4, 3, 224, 224))
```

---

## Knowledge Distillation

Transfer knowledge from a larger teacher (`resnet50`) to a compact student (`mobilenetv3_small_100`) by combining hard cross-entropy loss with temperature-scaled KL divergence:

```python
class DistillationLoss(nn.Module):
    def __init__(self, alpha: float = 0.7, temperature: float = 3.0):
        super().__init__()
        self.alpha = alpha
        self.temperature = temperature
        self.ce_loss = nn.CrossEntropyLoss()

    def forward(self, student_logits, teacher_logits, labels):
        hard_loss = self.ce_loss(student_logits, labels)
        student_soft = F.log_softmax(student_logits / self.temperature, dim=1)
        teacher_soft = F.softmax(teacher_logits / self.temperature, dim=1)
        soft_loss = F.kl_div(student_soft, teacher_soft, reduction="batchmean") * (self.temperature**2)
        return self.alpha * soft_loss + (1.0 - self.alpha) * hard_loss


teacher = ImageClassifier(backbone="hf-hub:timm/resnet50.a1_in1k", num_classes=10, compile_model="auto").eval()
student = ImageClassifier(backbone="timm/mobilenetv3_small_100.lamb_in1k", num_classes=10, compile_model="auto")

distill_loss = DistillationLoss(alpha=0.7, temperature=3.0)

with torch.inference_mode():
    teacher_logits = teacher(images)
loss = distill_loss(student(images), teacher_logits, labels)
```

---

## Comparison & Decision Guide

| Method | Typical Gain | Inference Cost | Best For |
|--------|--------------|----------------|----------|
| **Simple Ensemble** | +2–3% | `N ×` single model | Offline / batch evaluation with diverse architectures |
| **Weighted Ensemble** | +2.5–4% | `N ×` single model | Combining models with uneven accuracy on a validation split |
| **Knowledge Distillation** | +1–2% over scratch student | `1 ×` compact student | Production / edge deployment (can distill from an ensemble teacher) |

**Tuning tips:** start with temperature `T=3.0` and `alpha=0.7`, use diverse architectures (e.g., CNN + EfficientNet + ViT) in ensembles, and train distilled students 2–3× longer than standard runs.

## Run the Example

```bash
python examples/huggingface/hf_ensemble.py
```

## Related Examples

- [HuggingFace Hub Models](huggingface-hub.md)
- [Model Deployment](hf_deployment.md)
- [Hyperparameter Tuning](../utilities/hf_hyperparameter_tuning.md)
