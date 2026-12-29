"""Attention visualization for Vision Transformers."""

import math
from typing import Literal

import numpy as np
import torch
from PIL import Image
from torch import nn

from autotimm.interpretation.base import BaseInterpreter


def _register_vit_attention_hooks(
    model: nn.Module,
    attention_matrices: list[torch.Tensor],
    hooks: list,
    saved_fused_attn: list[tuple[nn.Module, bool]],
) -> None:
    """Register forward hooks to capture attention matrices from ViT / MHA layers.

    Supports:
    - ``timm`` ``Attention`` modules (temporarily disables ``fused_attn`` and
      hooks ``module.attn_drop`` where ``input[0]`` is the post-softmax
      ``(B, H, N, N)`` attention matrix).
    - ``nn.MultiheadAttention`` (handles both 4D ``(B, H, N, N)`` and 3D
      ``(B, N, N)`` attention weights).
    - Custom attention modules returning ``(output, attn_weights)``.
    """
    attention_matrices.clear()
    saved_fused_attn.clear()
    hooked_ids: set[int] = set()

    def _append_attn(attn: torch.Tensor) -> None:
        if attn.ndim == 3:
            attn = attn.unsqueeze(1)  # (B, 1, N, N)
        attention_matrices.append(attn.detach())

    def _attn_drop_hook(module, inp, output):
        if inp and isinstance(inp[0], torch.Tensor):
            attn = inp[0]
            if attn.ndim >= 3 and attn.shape[-1] == attn.shape[-2]:
                _append_attn(attn)

    def _tuple_attn_hook(module, inp, output):
        if (
            isinstance(output, tuple)
            and len(output) > 1
            and isinstance(output[1], torch.Tensor)
        ):
            attn = output[1]
            if attn.ndim >= 3 and attn.shape[-1] == attn.shape[-2]:
                _append_attn(attn)

    for name, module in model.named_modules():
        if id(module) in hooked_ids:
            continue

        # timm Attention modules expose attn_drop (and fused_attn)
        attn_drop = getattr(module, "attn_drop", None)
        if isinstance(attn_drop, nn.Module):
            if hasattr(module, "fused_attn"):
                saved_fused_attn.append((module, bool(module.fused_attn)))
                module.fused_attn = False
            hooks.append(attn_drop.register_forward_hook(_attn_drop_hook))
            hooked_ids.add(id(module))
            hooked_ids.add(id(attn_drop))
            continue

        # PyTorch MultiheadAttention
        if isinstance(module, nn.MultiheadAttention):
            hooks.append(module.register_forward_hook(_tuple_attn_hook))
            hooked_ids.add(id(module))
            continue

        # Custom attention modules returning (out, attn_weights)
        if (
            ("attn" in name.lower() or "attention" in module.__class__.__name__.lower())
            and "attn_drop" not in name.lower()
            and not isinstance(module, nn.Dropout)
        ):
            hooks.append(module.register_forward_hook(_tuple_attn_hook))
            hooked_ids.add(id(module))


def _restore_fused_attn(saved_fused_attn: list[tuple[nn.Module, bool]]) -> None:
    """Restore saved ``fused_attn`` flags on timm Attention modules."""
    for module, orig_val in saved_fused_attn:
        module.fused_attn = orig_val
    saved_fused_attn.clear()


def _reshape_tokens_to_grid(
    rollout_or_vec: torch.Tensor,
    model: nn.Module,
    from_patch: int | None = None,
) -> torch.Tensor:
    """Extract spatial patch attention and reshape into a 2D grid.

    Handles standard CLS-token ViTs, ViTs with register/distillation tokens
    (``num_prefix_tokens > 1``), and ViTs without a CLS token
    (``num_prefix_tokens == 0``).
    """
    backbone = getattr(model, "backbone", model)
    num_prefix = getattr(
        backbone,
        "num_prefix_tokens",
        getattr(model, "num_prefix_tokens", None),
    )

    if rollout_or_vec.ndim == 2:
        num_tokens = rollout_or_vec.shape[-1]
        if from_patch is not None:
            vec = rollout_or_vec[from_patch]
            if isinstance(num_prefix, int) and 0 <= num_prefix < num_tokens:
                patch_attn = vec[num_prefix:]
            else:
                s = math.isqrt(num_tokens - 1) if num_tokens > 1 else 1
                if num_tokens > 1 and s * s == num_tokens - 1:
                    patch_attn = vec[1:]
                elif math.isqrt(num_tokens) ** 2 == num_tokens:
                    patch_attn = vec
                else:
                    patch_attn = vec[-(s * s) :]
        else:
            if isinstance(num_prefix, int) and 0 <= num_prefix < num_tokens:
                if num_prefix == 0:
                    patch_attn = rollout_or_vec.mean(dim=0)
                else:
                    patch_attn = rollout_or_vec[0, num_prefix:]
            else:
                s_minus = math.isqrt(num_tokens - 1) if num_tokens > 1 else 1
                s_full = math.isqrt(num_tokens)
                if num_tokens > 1 and s_minus * s_minus == num_tokens - 1:
                    patch_attn = rollout_or_vec[0, 1:]
                elif s_full * s_full == num_tokens:
                    patch_attn = rollout_or_vec.mean(dim=0)
                else:
                    patch_attn = rollout_or_vec[0, -(s_minus * s_minus) :]
    else:
        patch_attn = rollout_or_vec

    # Check if patch_embed exposes exact non-square grid_size
    patch_embed = getattr(backbone, "patch_embed", None)
    grid_size = getattr(patch_embed, "grid_size", None)
    if (
        isinstance(grid_size, (tuple, list))
        and len(grid_size) == 2
        and grid_size[0] * grid_size[1] == patch_attn.shape[0]
    ):
        return patch_attn.reshape(int(grid_size[0]), int(grid_size[1]))

    side = math.isqrt(patch_attn.shape[0])
    if side * side != patch_attn.shape[0]:
        patch_attn = patch_attn[-(side * side) :]
    return patch_attn.reshape(side, side)


class AttentionRollout(BaseInterpreter):
    """
    Attention Rollout for Vision Transformers.

    Computes attention flow through transformer layers by recursively
    multiplying attention matrices, showing which input patches the
    model attends to for making predictions.

    Reference:
        Abnar & Zuidema "Quantifying Attention Flow in Transformers" (ACL 2020)

    Args:
        model: Vision Transformer model
        head_fusion: How to combine attention from multiple heads:
            - 'mean': Average across heads (default)
            - 'max': Take maximum across heads
            - 'min': Take minimum across heads
        discard_ratio: Discard lowest attention values (default: 0.9)
        use_cuda: Whether to use CUDA if available

    Example:
        >>> from autotimm import ImageClassifier
        >>> from autotimm.interpretation import AttentionRollout
        >>> model = ImageClassifier(backbone="vit_base_patch16_224", num_classes=10)
        >>> attention = AttentionRollout(model, head_fusion='mean')
        >>> attention_map = attention(image)
    """

    def __init__(
        self,
        model: nn.Module,
        head_fusion: Literal["mean", "max", "min"] = "mean",
        discard_ratio: float = 0.9,
        use_cuda: bool = True,
    ):
        self.model = model
        self.model.eval()
        self.device = torch.device(
            "cuda" if use_cuda and torch.cuda.is_available() else "cpu"
        )
        self.model.to(self.device)

        # Unwrap torch.compile'd modules so hooks fire correctly
        self._unwrap_compiled_modules()

        self.head_fusion = head_fusion
        self.discard_ratio = discard_ratio

        # Storage for attention matrices
        self.attention_matrices = []
        self._hooks = []
        self._saved_fused_attn = []

        # Don't need target layer for attention rollout
        self.target_layer = None
        self.activations = None
        self.gradients = None

    def _register_attention_hooks(self):
        """Register hooks to capture attention matrices from transformer blocks."""
        _register_vit_attention_hooks(
            self.model,
            self.attention_matrices,
            self._hooks,
            self._saved_fused_attn,
        )

    def _remove_hooks(self):
        """Remove all registered hooks and restore fused_attn flags."""
        super()._remove_hooks()
        if hasattr(self, "_saved_fused_attn"):
            _restore_fused_attn(self._saved_fused_attn)

    def explain(
        self,
        image: Image.Image | np.ndarray | torch.Tensor,
        target_class: int | None = None,
    ) -> np.ndarray:
        """
        Generate attention rollout map.

        Args:
            image: Input image
            target_class: Not used for attention rollout (kept for API compatibility)

        Returns:
            Attention map as numpy array in [0, 1]
        """
        self._register_attention_hooks()
        try:
            # Preprocess image
            input_tensor = self._preprocess_image(image)

            # Forward pass
            with torch.inference_mode():
                _ = self.model(input_tensor)
        finally:
            self._remove_hooks()

        # If no attention matrices captured, return error
        if len(self.attention_matrices) == 0:
            raise ValueError(
                "No attention matrices captured. Model may not be a Vision Transformer "
                "or attention format is not supported. "
                "Supported formats: timm ViT models and nn.MultiheadAttention."
            )

        # Compute attention rollout
        attention_map = self._compute_rollout()

        return attention_map

    def _compute_rollout(self) -> np.ndarray:
        """
        Compute attention rollout from captured attention matrices.

        Returns:
            Attention map as numpy array normalized to [0, 1]
        """
        # Start with identity matrix
        num_tokens = self.attention_matrices[0].shape[-1]
        rollout = torch.eye(num_tokens, device=self.attention_matrices[0].device)

        # Roll out through layers
        for attn_matrix in self.attention_matrices:
            # Normalize 3D (B, N, N) -> 4D (B, 1, N, N) so head fusion never
            # collapses token dimensions.
            if attn_matrix.ndim == 3:
                attn_matrix = attn_matrix.unsqueeze(1)

            # Fuse heads: (B, H, N, N) -> (B, N, N)
            if self.head_fusion == "mean":
                attn_matrix = attn_matrix.mean(dim=1)
            elif self.head_fusion == "max":
                attn_matrix = attn_matrix.max(dim=1)[0]
            elif self.head_fusion == "min":
                attn_matrix = attn_matrix.min(dim=1)[0]

            attn_matrix = attn_matrix[0]  # (N, N)

            # Discard lowest attention values
            if self.discard_ratio > 0:
                flat = attn_matrix.reshape(-1)
                threshold_index = min(
                    int(flat.shape[0] * self.discard_ratio), flat.shape[0] - 1
                )
                threshold = torch.sort(flat)[0][threshold_index]
                attn_matrix = torch.where(
                    attn_matrix < threshold, torch.zeros_like(attn_matrix), attn_matrix
                )

            # Add residual connection (identity)
            attn_matrix = attn_matrix + torch.eye(
                num_tokens, device=attn_matrix.device
            )

            # Normalize rows
            attn_matrix = attn_matrix / attn_matrix.sum(dim=-1, keepdim=True)

            # Multiply with rollout
            rollout = torch.matmul(attn_matrix, rollout)

        # Extract spatial patch attention and reshape to 2D grid
        attention_map = _reshape_tokens_to_grid(rollout, self.model)

        # Min-max normalize to [0, 1]
        attn_min = attention_map.min()
        attn_max = attention_map.max()
        if attn_max > attn_min:
            attention_map = (attention_map - attn_min) / (attn_max - attn_min)

        return attention_map.cpu().numpy()

    def visualize(
        self,
        attention_map: np.ndarray,
        image: Image.Image | np.ndarray,
        save_path: str | None = None,
        alpha: float = 0.5,
        colormap: str = "viridis",
    ) -> np.ndarray:
        """
        Visualize attention map overlaid on image.

        Args:
            attention_map: Attention map from explain()
            image: Original image
            save_path: Optional path to save visualization
            alpha: Overlay transparency
            colormap: Matplotlib colormap name

        Returns:
            Visualization as numpy array
        """
        from autotimm.interpretation.visualization.heatmap import overlay_heatmap

        # Convert image to numpy if needed
        if isinstance(image, Image.Image):
            image = np.array(image)

        # Create overlay
        overlayed = overlay_heatmap(
            image,
            attention_map,
            alpha=alpha,
            colormap=colormap,
            resize_heatmap=True,
        )

        # Save if requested
        if save_path:
            Image.fromarray(overlayed).save(save_path)

        return overlayed


class AttentionFlow(BaseInterpreter):
    """
    Visualize attention flow between specific patches in Vision Transformers.

    Shows how attention flows from one patch to other patches through
    the network, useful for understanding spatial relationships learned
    by the model.

    Args:
        model: Vision Transformer model
        use_cuda: Whether to use CUDA if available

    Example:
        >>> from autotimm.interpretation import AttentionFlow
        >>> flow = AttentionFlow(model)
        >>> flow_map = flow(image, from_patch=50, layer_idx=-1)
    """

    def __init__(
        self,
        model: nn.Module,
        use_cuda: bool = True,
    ):
        self.model = model
        self.model.eval()
        self.device = torch.device(
            "cuda" if use_cuda and torch.cuda.is_available() else "cpu"
        )
        self.model.to(self.device)

        self._unwrap_compiled_modules()

        self.attention_matrices = []
        self._hooks = []
        self._saved_fused_attn = []
        self.target_layer = None
        self.activations = None
        self.gradients = None

    def explain(
        self,
        image: Image.Image | np.ndarray | torch.Tensor,
        target_class: int | None = None,
        from_patch: int = 0,
        layer_idx: int = -1,
    ) -> np.ndarray:
        """Generate attention flow map from a source patch."""
        return self.get_attention_flow(
            image, from_patch=from_patch, layer_idx=layer_idx
        )

    def __call__(
        self,
        image: Image.Image | np.ndarray | torch.Tensor,
        from_patch: int,
        layer_idx: int = -1,
    ) -> np.ndarray:
        """
        Compute attention flow from specific patch.

        Args:
            image: Input image
            from_patch: Source patch index (0 = CLS token)
            layer_idx: Layer to visualize (-1 = last layer)

        Returns:
            Attention flow map as numpy array
        """
        return self.get_attention_flow(image, from_patch, layer_idx)

    def _remove_hooks(self):
        """Remove all registered hooks and restore fused_attn flags."""
        super()._remove_hooks()
        if hasattr(self, "_saved_fused_attn"):
            _restore_fused_attn(self._saved_fused_attn)

    def get_attention_flow(
        self,
        image: Image.Image | np.ndarray | torch.Tensor,
        from_patch: int,
        layer_idx: int = -1,
    ) -> np.ndarray:
        """
        Get attention flow from a specific patch at a specific layer.

        Args:
            image: Input image
            from_patch: Source patch index
            layer_idx: Layer index (-1 for last layer)

        Returns:
            Attention flow map
        """
        self._register_attention_hooks()
        try:
            input_tensor = self._preprocess_image(image)

            # Forward pass
            with torch.inference_mode():
                _ = self.model(input_tensor)
        finally:
            self._remove_hooks()

        if len(self.attention_matrices) == 0:
            raise ValueError("No attention matrices captured.")

        # Get attention from specified layer
        attn_matrix = self.attention_matrices[layer_idx]
        if attn_matrix.ndim == 3:
            attn_matrix = attn_matrix.unsqueeze(1)

        # Average across heads -> (N, N)
        attn_matrix = attn_matrix.mean(dim=1)[0]

        # Extract spatial attention from from_patch and reshape to 2D grid
        attention_map = _reshape_tokens_to_grid(
            attn_matrix, self.model, from_patch=from_patch
        )

        return attention_map.cpu().numpy()

    def _register_attention_hooks(self):
        """Register hooks to capture attention matrices."""
        _register_vit_attention_hooks(
            self.model,
            self.attention_matrices,
            self._hooks,
            self._saved_fused_attn,
        )

    def __del__(self):
        """Cleanup hooks and fused_attn flags on deletion."""
        if hasattr(self, "_hooks"):
            self._remove_hooks()


__all__ = [
    "AttentionFlow",
    "AttentionRollout",
]
