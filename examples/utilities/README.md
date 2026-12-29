# Utility Examples

Reproducibility and loss-function customization examples for AutoTimm.

## Scripts

| Script | Description |
|--------|-------------|
| `reproducibility.py` | Seeding with `seed_everything(..., deterministic=True/False)`, resetting global deterministic state, and `AutoTrainer(seed=..., deterministic=...)` |
| `custom_loss_functions.py` | Exploring `LossRegistry`, built-in aliases (`"ce"`, `"combined"`, `"dice"`, `"focal"`), custom `nn.Module` losses, and `register_custom_loss()` |

## Quick Start

```bash
# Reproducibility and determinism patterns
python examples/utilities/reproducibility.py

# Built-in and custom loss functions
python examples/utilities/custom_loss_functions.py
```

## See Also

- Older/superseded examples are archived in [`../deprecated/`](../deprecated/).
