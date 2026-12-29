"""Integrated Gradients implementation for attribution."""

from typing import Literal

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

from autotimm.interpretation.base import BaseInterpreter


class IntegratedGradients(BaseInterpreter):
    """
    Integrated Gradients: Attribution method through path integration.

    Integrated Gradients attributes a prediction to input features by
    integrating gradients along a path from a baseline to the input.
    This provides a principled attribution that satisfies completeness
    and sensitivity axioms.

    Reference:
        Sundararajan et al. "Axiomatic Attribution for Deep Networks"
        (ICML 2017)

    Args:
        model: PyTorch model to interpret
        baseline: Baseline type or custom tensor:
            - 'black': All zeros (default)
            - 'white': All ones
            - 'blur': Gaussian blurred version of input
            - 'random': Random noise
            - torch.Tensor: Custom baseline
        steps: Number of integration steps (default: 50)
        use_cuda: Whether to use CUDA if available

    Example:
        >>> from autotimm import ImageClassifier
        >>> from autotimm.interpretation import IntegratedGradients
        >>> model = ImageClassifier(backbone="resnet18", num_classes=10)
        >>> ig = IntegratedGradients(model, baseline='black', steps=50)
        >>> attribution = ig(image, target_class=5)
    """

    def __init__(
        self,
        model: torch.nn.Module,
        baseline: Literal["black", "white", "blur", "random"] | torch.Tensor = "black",
        steps: int = 50,
        use_cuda: bool = True,
        device: torch.device | str | None = None,
        *,
        _preserve_model_state: bool = False,
    ):
        # Don't call super().__init__ with target_layer since IG doesn't need it
        self.model = model
        if not _preserve_model_state:
            self.model.eval()

        if device is not None:
            self.device = torch.device(device)
        elif _preserve_model_state:
            model_device = getattr(model, "device", None)
            if isinstance(model_device, torch.device):
                self.device = model_device
            else:
                try:
                    self.device = next(model.parameters()).device
                except StopIteration:
                    self.device = torch.device("cpu")
        else:
            self.device = torch.device(
                "cuda" if use_cuda and torch.cuda.is_available() else "cpu"
            )

        if not _preserve_model_state:
            self.model.to(self.device)
            # Unwrap torch.compile'd modules so backward() can reach leaf inputs
            self._unwrap_compiled_modules()

        self.baseline_type = baseline if isinstance(baseline, str) else "custom"
        self.custom_baseline = baseline if isinstance(baseline, torch.Tensor) else None
        self.steps = steps

        # IG doesn't use target layer, but we need these for compatibility
        self.target_layer = None
        self.activations = None
        self.gradients = None
        self._hooks = []

    def _generate_baseline(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """
        Generate baseline based on type.

        Args:
            input_tensor: Input tensor to match shape

        Returns:
            Baseline tensor
        """
        if self.custom_baseline is not None:
            baseline = self.custom_baseline.to(self.device)
            if baseline.shape != input_tensor.shape:
                raise ValueError(
                    f"Custom baseline shape {baseline.shape} doesn't match "
                    f"input shape {input_tensor.shape}"
                )
            return baseline

        if self.baseline_type == "black":
            return torch.zeros_like(input_tensor)
        elif self.baseline_type == "white":
            return torch.ones_like(input_tensor)
        elif self.baseline_type == "blur":
            # Apply Gaussian blur directly on float32 tensor so normalized
            # (possibly negative) values and 1-channel inputs are preserved.
            _, _, h, w = input_tensor.shape
            k_h = max(min(51, h - (1 - h % 2)), 1)
            k_w = max(min(51, w - (1 - w % 2)), 1)
            sigma = min(20.0, max(float(min(k_h, k_w)) / 3.0, 0.1))
            blurred = TF.gaussian_blur(
                input_tensor.detach().float(),
                kernel_size=[k_h, k_w],
                sigma=[sigma, sigma],
            )
            return blurred.to(dtype=input_tensor.dtype, device=self.device)
        elif self.baseline_type == "random":
            return torch.rand_like(input_tensor)
        else:
            raise ValueError(f"Unknown baseline type: {self.baseline_type}")

    def explain(
        self,
        image: Image.Image | np.ndarray | torch.Tensor,
        target_class: int | None = None,
        normalize: bool = True,
    ) -> np.ndarray:
        """
        Generate Integrated Gradients attribution.

        Args:
            image: Input image
            target_class: Target class to explain (None = predicted class)
            normalize: Whether to normalize attribution to [0, 1]

        Returns:
            Attribution map as numpy array
        """
        # Preprocess image
        input_tensor = self._preprocess_image(image)

        # Get predicted class if needed
        with torch.no_grad():
            output = self.model(input_tensor)
            if isinstance(output, dict):
                output = output.get("logits", output.get("output", output))
            if target_class is None:
                target_class = output.argmax(dim=1).item()

        # Generate baseline
        baseline = self._generate_baseline(input_tensor)

        # Compute integrated gradients
        attribution = self._compute_integrated_gradients(
            input_tensor, baseline, target_class
        )

        # Sum across channels to get spatial attribution (keep 2D shape)
        attribution = attribution.sum(dim=1)[0]

        # Normalize if requested
        if normalize:
            attribution = torch.abs(attribution)
            attribution = attribution - attribution.min()
            attribution = attribution / (attribution.max() + 1e-8)

        return attribution.cpu().numpy()

    def _compute_integrated_gradients(
        self,
        input_tensor: torch.Tensor,
        baseline: torch.Tensor,
        target_class: int,
    ) -> torch.Tensor:
        """
        Compute integrated gradients along path from baseline to input.

        Uses the Riemann sum approximation: sample at alpha = k/m for
        k = 1, ..., m (excluding the baseline at alpha=0), average the
        gradients, and multiply by (input - baseline).

        Args:
            input_tensor: Input tensor
            baseline: Baseline tensor
            target_class: Target class index

        Returns:
            Integrated gradients
        """
        # Accumulate gradients
        accumulated_gradients = torch.zeros_like(input_tensor)
        diff = (input_tensor - baseline).detach()

        # Integrate gradients along path (k=1..steps, exclude baseline)
        with torch.enable_grad():
            for step in range(1, self.steps + 1):
                # Linear interpolation
                alpha = step / self.steps
                interpolated = (baseline + alpha * diff).detach().requires_grad_(True)

                # Forward pass
                output = self.model(interpolated)
                if isinstance(output, dict):
                    output = output.get("logits", output.get("output", output))

                # Backward pass
                self.model.zero_grad()
                target_score = output[0, target_class]
                target_score.backward()

                # Accumulate gradients
                if interpolated.grad is not None:
                    accumulated_gradients += interpolated.grad.detach().clone()

        # Average gradients and multiply by (input - baseline)
        averaged_gradients = accumulated_gradients / self.steps
        integrated_gradients = diff * averaged_gradients

        return integrated_gradients.detach()

    def visualize_polarity(
        self,
        attribution: np.ndarray,
        image: Image.Image | np.ndarray,
        save_path: str | None = None,
    ):
        """
        Visualize positive and negative attributions separately.

        Args:
            attribution: Attribution map from explain()
            image: Original image
            save_path: Optional path to save visualization
        """
        import matplotlib.pyplot as plt

        # Convert image to numpy if needed
        if isinstance(image, Image.Image):
            image = np.array(image)

        # Split into positive and negative
        pos_attr = np.maximum(attribution, 0)
        neg_attr = np.maximum(-attribution, 0)

        # Normalize
        if pos_attr.max() > 0:
            pos_attr = pos_attr / pos_attr.max()
        if neg_attr.max() > 0:
            neg_attr = neg_attr / neg_attr.max()

        # Create figure
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))

        # Original
        axes[0].imshow(image)
        axes[0].set_title("Original", fontsize=12, fontweight="bold")
        axes[0].axis("off")

        # Positive attribution
        axes[1].imshow(pos_attr, cmap="Reds")
        axes[1].set_title("Positive Attribution", fontsize=12, fontweight="bold")
        axes[1].axis("off")

        # Negative attribution
        axes[2].imshow(neg_attr, cmap="Blues")
        axes[2].set_title("Negative Attribution", fontsize=12, fontweight="bold")
        axes[2].axis("off")

        # Combined
        # Create RGB visualization: R=positive, B=negative, G=0
        combined = np.zeros((*attribution.shape, 3))
        combined[:, :, 0] = pos_attr  # Red channel
        combined[:, :, 2] = neg_attr  # Blue channel
        axes[3].imshow(combined)
        axes[3].set_title("Combined (R=Pos, B=Neg)", fontsize=12, fontweight="bold")
        axes[3].axis("off")

        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")

        plt.close(fig)

    def get_completeness_score(
        self,
        image: Image.Image | np.ndarray | torch.Tensor,
        attribution: np.ndarray,
        target_class: int | None = None,
    ) -> float:
        """
        Compute completeness score (attribution sum vs score difference).

        For Integrated Gradients, the completeness axiom states that the
        sum of attributions should equal the difference between the model
        output at the input and the baseline.

        Args:
            image: Input image
            attribution: Attribution map
            target_class: Target class

        Returns:
            Completeness score (should be close to 0 for perfect completeness)
        """
        input_tensor = self._preprocess_image(image)
        baseline = self._generate_baseline(input_tensor)

        with torch.no_grad():
            # Score at input
            output_input = self.model(input_tensor)
            if isinstance(output_input, dict):
                output_input = output_input.get(
                    "logits", output_input.get("output", output_input)
                )

            # Score at baseline
            output_baseline = self.model(baseline)
            if isinstance(output_baseline, dict):
                output_baseline = output_baseline.get(
                    "logits", output_baseline.get("output", output_baseline)
                )

            if target_class is None:
                target_class = output_input.argmax(dim=1).item()

            score_diff = (
                output_input[0, target_class] - output_baseline[0, target_class]
            ).item()

        # Use the passed attribution directly to verify completeness
        if isinstance(attribution, torch.Tensor):
            attr_sum = float(attribution.detach().sum().item())
        else:
            attr_sum = float(np.asarray(attribution).sum())

        # Completeness error
        completeness_error = abs(score_diff - attr_sum)

        return completeness_error


class SmoothGrad:
    """
    SmoothGrad: Noise reduction for attribution methods.

    SmoothGrad adds Gaussian noise to the input multiple times and
    averages the resulting attributions. This reduces noise in the
    attribution maps and provides smoother visualizations.

    Reference:
        Smilkov et al. "SmoothGrad: removing noise by adding noise"
        (ICML 2017 Workshop)

    Args:
        base_explainer: Base interpretation method (GradCAM, IntegratedGradients, etc.)
        noise_level: Standard deviation of Gaussian noise (default: 0.15)
        num_samples: Number of noisy samples (default: 50)

    Example:
        >>> from autotimm.interpretation import GradCAM, SmoothGrad
        >>> base = GradCAM(model)
        >>> smooth = SmoothGrad(base, noise_level=0.15, num_samples=50)
        >>> attribution = smooth(image, target_class=5)
    """

    def __init__(
        self,
        base_explainer: BaseInterpreter,
        noise_level: float = 0.15,
        num_samples: int = 50,
    ):
        if not hasattr(base_explainer, "explain"):
            # A bare model was passed instead of an explainer — wrap it in
            # GradCAM so SmoothGrad(model) works like GradCAM(model) does.
            from autotimm.interpretation.gradcam import GradCAM

            base_explainer = GradCAM(base_explainer)
        self.base_explainer = base_explainer
        self.noise_level = noise_level
        self.num_samples = num_samples

    def __call__(
        self,
        image: Image.Image | np.ndarray | torch.Tensor,
        target_class: int | None = None,
        **kwargs,
    ) -> np.ndarray:
        """
        Generate smoothed attribution.

        Args:
            image: Input image
            target_class: Target class to explain
            **kwargs: Additional arguments for base explainer

        Returns:
            Smoothed attribution map
        """
        return self.explain(image, target_class, **kwargs)

    def _preprocess_image(
        self, image: Image.Image | np.ndarray | torch.Tensor
    ) -> torch.Tensor:
        """Delegate preprocessing to the base explainer."""
        return self.base_explainer._preprocess_image(image)

    def explain(
        self,
        image: Image.Image | np.ndarray | torch.Tensor,
        target_class: int | None = None,
        **kwargs,
    ) -> np.ndarray:
        """
        Generate smoothed attribution by averaging over noisy samples.

        Args:
            image: Input image
            target_class: Target class to explain
            **kwargs: Additional arguments for base explainer

        Returns:
            Smoothed attribution map
        """
        # Preprocess to tensor
        input_tensor = self.base_explainer._preprocess_image(image)

        # Resolve target_class on the clean input before adding noise so all
        # noisy samples explain the same class.
        if target_class is None:
            with torch.no_grad():
                output = self.base_explainer.model(input_tensor)
                if isinstance(output, dict):
                    output = output.get(
                        "logits", output.get("output", next(iter(output.values())))
                    )
                if output.ndim == 4:
                    target_class = int(output.mean(dim=(2, 3)).argmax(dim=1).item())
                else:
                    target_class = int(output.argmax(dim=1).item())

        # Accumulate attributions
        accumulated_attr = None

        for _ in range(self.num_samples):
            # Add Gaussian noise. No clamping to [0, 1]: `input_tensor` comes
            # from BaseInterpreter._preprocess_image, which normalizes with
            # ImageNet (or backbone-specific) mean/std — values are not bounded
            # to [0, 1], so clamping there would silently destroy most of the
            # signal before attribution is computed.
            noise = torch.randn_like(input_tensor) * self.noise_level
            noisy_input = input_tensor + noise

            # Get attribution from base explainer
            attr = self.base_explainer.explain(noisy_input, target_class, **kwargs)

            # Accumulate
            if accumulated_attr is None:
                accumulated_attr = attr.astype(np.float64, copy=True)
            else:
                accumulated_attr += attr

        # Average
        smoothed_attr = (accumulated_attr / self.num_samples).astype(np.float32)

        return smoothed_attr

    def __enter__(self):
        """Enter context manager."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Remove hooks on the underlying explainer when exiting context manager."""
        if hasattr(self.base_explainer, "_remove_hooks"):
            self.base_explainer._remove_hooks()
        return False


__all__ = [
    "IntegratedGradients",
    "SmoothGrad",
]
