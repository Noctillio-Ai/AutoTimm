"""Fine-tune a Vision Transformer in two phases (linear probe then full fine-tune).

This example demonstrates:
- Two-phase ViT fine-tuning using ``freeze_backbone=True`` and ``model.unfreeze_backbone()``
- One-run alternative using ``GradualUnfreezeCallback`` and ``warmup_epochs=3``
  (pass ``--single-run``), or end-to-end fine-tuning with ``backbone_lr_mult``
  and ``layer_decay``
- Configuring stochastic depth via ``BackboneConfig``
- Concise default metrics via ``metrics="default"`` and ``compile_model="auto"``
- Model inspection via ``model.summary()`` and direct raw-image ``model.predict()``

Usage:
    python examples/getting_started/vit_finetuning.py
    python examples/getting_started/vit_finetuning.py --single-run
"""

import argparse

from autotimm import (
    AutoTrainer,
    BackboneConfig,
    GradualUnfreezeCallback,
    ImageClassifier,
    ImageDataModule,
    LoggerConfig,
    LoggingConfig,
)


def run_single_phase_gradual_unfreeze(
    data: ImageDataModule, backbone_cfg: BackboneConfig
) -> ImageClassifier:
    """Single-run alternative with progressive unfreezing and warmup."""
    print("\n" + "=" * 60)
    print("Single-Run Fine-Tuning (GradualUnfreezeCallback + warmup)")
    print("=" * 60)

    # Note: Use GradualUnfreezeCallback for progressive unfreezing from a frozen
    # backbone, or use layer_decay (without GradualUnfreezeCallback) for end-to-end
    # layer-wise LR decay from epoch 0.
    model = ImageClassifier(
        backbone=backbone_cfg,
        num_classes=data.num_classes,
        metrics="default",
        logging_config=LoggingConfig(
            log_learning_rate=True,
            log_gradient_norm=False,
        ),
        optimizer="adamw",
        lr=1e-3,
        weight_decay=0.05,
        scheduler="cosine",
        warmup_epochs=3,
        compile_model="auto",
    )

    print(model.summary()["formatted"])

    # Freezes backbone for epochs 0..2, then unfreezes 2 transformer blocks per epoch
    # from deepest to shallowest while syncing the active optimizer and cosine scheduler.
    trainer = AutoTrainer(
        max_epochs=25,
        precision="bf16-mixed",
        gradient_clip_val=1.0,
        tuner_config=False,
        callbacks=[
            GradualUnfreezeCallback(
                unfreeze_epoch=3,
                blocks_per_step=2,
                backbone_lr_mult=0.1,
            ),
        ],
        logger=[
            LoggerConfig(
                backend="wandb",
                params={"project": "vit-finetune", "name": "gradual-unfreeze"},
            ),
        ],
        checkpoint_monitor="val/accuracy",
        checkpoint_mode="max",
    )

    trainer.fit(model, datamodule=data)
    trainer.test(model, datamodule=data)
    return model


def main():
    parser = argparse.ArgumentParser(description="Fine-tune a Vision Transformer.")
    parser.add_argument(
        "--single-run",
        action="store_true",
        help="Use a single trainer.fit() run with GradualUnfreezeCallback and warmup_epochs=3.",
    )
    args = parser.parse_args()

    # 1. Data
    data = ImageDataModule(
        data_dir="/path/to/your/dataset",
        image_size=224,
        batch_size=32,
        num_workers=4,
        augmentation_preset="randaugment",
        image_backend="auto",  # Options: "auto", "pil", "opencv"
    )
    data.setup("fit")
    print(f"Number of classes: {data.num_classes}")

    # 2. Backbone with stochastic depth
    backbone_cfg = BackboneConfig(
        model_name="vit_base_patch16_224",
        pretrained=True,
        drop_path_rate=0.1,
    )

    if args.single_run:
        run_single_phase_gradual_unfreeze(data, backbone_cfg)
        return

    # 3. Phase 1: Linear probing -- freeze backbone, train only the head
    print("\n" + "=" * 60)
    print("Phase 1: Linear Probing (frozen backbone)")
    print("=" * 60)

    model = ImageClassifier(
        backbone=backbone_cfg,
        num_classes=data.num_classes,
        metrics="default",
        logging_config=LoggingConfig(
            log_learning_rate=True,
            log_gradient_norm=False,
        ),
        lr=1e-2,
        scheduler="cosine",
        freeze_backbone=True,
        compile_model="auto",
    )

    print(model.summary()["formatted"])

    trainer = AutoTrainer(
        max_epochs=5,
        precision="bf16-mixed",
        logger=[
            LoggerConfig(
                backend="wandb",
                params={"project": "vit-finetune", "name": "linear-probe"},
            ),
        ],
        checkpoint_monitor="val/accuracy",
        checkpoint_mode="max",
    )

    trainer.fit(model, datamodule=data)

    # 4. Phase 2: Full fine-tuning -- unfreeze backbone with a lower learning rate
    print("\n" + "=" * 60)
    print("Phase 2: Full Fine-Tuning (unfrozen backbone)")
    print("=" * 60)

    model.unfreeze_backbone()
    model._lr = 1e-4

    trainer = AutoTrainer(
        max_epochs=20,
        precision="bf16-mixed",
        gradient_clip_val=1.0,
        logger=[
            LoggerConfig(
                backend="wandb",
                params={"project": "vit-finetune", "name": "full-finetune"},
            ),
        ],
        checkpoint_monitor="val/accuracy",
        checkpoint_mode="max",
    )

    trainer.fit(model, datamodule=data)
    trainer.test(model, datamodule=data)

    # 5. Direct raw-image inference
    # probs = model.predict("/path/to/test_image.jpg", return_probs=True)
    # print("Predicted class index:", int(probs.argmax(dim=-1).item()))


if __name__ == "__main__":
    main()
