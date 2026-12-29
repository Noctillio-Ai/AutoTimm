"""Demonstrate multi-GPU and distributed training.

This example demonstrates:
- Training on multiple GPUs using DDP (Distributed Data Parallel)
- Configuring ``accelerator`` and ``devices`` (including explicit GPU lists like ``devices=[0, 1]``)
- Gradient accumulation and mixed precision (``bf16-mixed`` / ``16-mixed``)
- Concise default metrics via ``metrics="default"``, ``compile_model="auto"``,
  and ``model.summary()``

Usage:
    python examples/data_training/multi_gpu_training.py
"""

import torch

from autotimm import (
    AutoTrainer,
    ImageClassifier,
    ImageDataModule,
    LoggerConfig,
    LoggingConfig,
)


def main():
    # Data - adjust per-GPU batch_size for multi-GPU
    # Effective batch size = batch_size * num_gpus * accumulate_grad_batches
    data = ImageDataModule(
        data_dir="./data",
        dataset_name="CIFAR10",
        image_size=224,
        batch_size=64,  # Per-GPU batch size
        num_workers=4,  # Per-GPU workers
    )

    # Model with metrics="default" (Accuracy + macro F1) and compile_model="auto"
    model = ImageClassifier(
        backbone="resnet50",
        num_classes=10,
        metrics="default",
        logging_config=LoggingConfig(
            log_learning_rate=True,
            log_gradient_norm=True,
        ),
        lr=1e-3,  # Base learning rate -- consider scaling with world size
        scheduler="cosine",
        label_smoothing=0.1,
        compile_model="auto",
    )

    print(model.summary()["formatted"])

    # ========================================================================
    # Option 1: Automatic accelerator & device detection (recommended)
    # ========================================================================
    print("\n" + "=" * 60)
    print("Option 1: Automatic GPU detection")
    print("=" * 60)

    trainer_auto = AutoTrainer(
        max_epochs=10,
        accelerator="auto",
        devices="auto",
        logger=[
            LoggerConfig(backend="tensorboard", params={"save_dir": "logs/multi_gpu"}),
        ],
        checkpoint_monitor="val/accuracy",
        checkpoint_mode="max",
    )
    print(f"  Accelerator: {trainer_auto.accelerator}")
    print(f"  Devices: {trainer_auto.num_devices}")

    # ========================================================================
    # Option 2: Explicit GPU selection (devices=[0, 1]), DDP, & accumulation
    # ========================================================================
    print("\n" + "=" * 60)
    print("Option 2: Multi-GPU recipes (requires >= 2 CUDA GPUs)")
    print("=" * 60)

    if torch.cuda.is_available() and torch.cuda.device_count() >= 2:
        # Select specific GPUs by index (e.g. devices=[0, 1]) with DDP
        trainer_2gpu = AutoTrainer(
            max_epochs=10,
            accelerator="gpu",
            devices=[0, 1],
            strategy="ddp",
            precision="bf16-mixed",  # Use "16-mixed" on pre-Ampere GPUs
            accumulate_grad_batches=4,  # Effective batch size = 64 * 2 * 4 = 512
            gradient_clip_val=1.0,
            logger=[
                LoggerConfig(backend="tensorboard", params={"save_dir": "logs/2gpu"}),
            ],
            checkpoint_monitor="val/accuracy",
            checkpoint_mode="max",
        )
        print(f"  Configured 2-GPU DDP trainer on devices={trainer_2gpu.device_ids}")
    else:
        print(
            "  Skipped live multi-GPU instantiation (< 2 CUDA GPUs available).\n"
            "  On a multi-GPU node, use:\n"
            "    AutoTrainer(\n"
            "        max_epochs=10,\n"
            "        accelerator='gpu',\n"
            "        devices=[0, 1],       # Or devices=2 / devices='auto'\n"
            "        strategy='ddp',       # Or 'fsdp' / 'deepspeed_stage_2'\n"
            "        precision='bf16-mixed',\n"
            "        accumulate_grad_batches=4,\n"
            "    )"
        )

    # ========================================================================
    # Run training with automatic device selection
    # ========================================================================
    print("\n" + "=" * 60)
    print("Running training with automatic device detection...")
    print("=" * 60)

    trainer_auto.fit(model, datamodule=data)
    trainer_auto.test(model, datamodule=data)


if __name__ == "__main__":
    main()
