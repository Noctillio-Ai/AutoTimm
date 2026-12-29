# Model Interpretation & Explainability

Model interpretation, quantitative evaluation, feature analysis, and interactive visualization examples.

## Examples

| File | Description |
|------|-------------|
| `interpretation_demo.py` | Context-managed `GradCAM`, `GradCAMPlusPlus`, `IntegratedGradients`, `SmoothGrad`, working ViT `AttentionRollout` / `AttentionFlow`, native `explain_detection()` & `explain_segmentation()`, `FeatureVisualizer`, training callbacks, `BatchProcessor`, `ExplanationCache`, and `autotimm interpret` CLI |
| `interpretation_metrics_demo.py` | Quantitative evaluation metrics: deletion, insertion, sensitivity-n, parameter/data randomization sanity checks, and pointing game |
| `interactive_visualization_demo.py` | Interactive Plotly heatmap overlays, method comparisons, and standalone HTML reports |
| `comprehensive_interpretation_tutorial.ipynb` | End-to-end Jupyter notebook tutorial covering all methods, metrics, ViT attention, detection, feature visualization, and optimization |

## Quick Start

```bash
# Run comprehensive interpretation examples (CNNs, ViTs, detection, segmentation, features)
python examples/interpretation/interpretation_demo.py

# Evaluate explanation quality quantitatively
python examples/interpretation/interpretation_metrics_demo.py

# Generate interactive Plotly HTML visualizations (requires: pip install plotly)
python examples/interpretation/interactive_visualization_demo.py

# Run interpretation directly from the unified CLI
autotimm interpret --checkpoint best-model.ckpt --image photo.jpg --output-dir outputs/interpret/

# Open the Jupyter tutorial
jupyter notebook examples/interpretation/comprehensive_interpretation_tutorial.ipynb
```

## Available Methods

- **GradCAM / GradCAM++** — Class activation maps for CNNs and detection/segmentation adapters
- **Integrated Gradients** — Axiomatically sound pixel-level attribution with polarity visualization
- **SmoothGrad** — Gaussian noise averaging wrapper for smoother attribution maps
- **AttentionRollout / AttentionFlow** — Native attention visualization for `timm` Vision Transformers
- **FeatureVisualizer** — Layer feature-map grids, channel statistics, and cross-layer comparison

## See Also

- Older/superseded examples are archived in [`../deprecated/`](../deprecated/).
