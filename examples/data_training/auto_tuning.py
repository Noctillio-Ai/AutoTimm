"""Demonstrate automatic learning rate and batch size finding.

This example demonstrates:
- Using ``TunerConfig`` for automatic hyperparameter tuning
- Finding optimal learning rate before training (``auto_lr=True``)
- Finding optimal batch size that fits in GPU memory (``auto_batch_size=True``)
- Combining both tuners or using them independently
- Concise default metrics via ``metrics="default"``, ``compile_model="auto"``,
  and ``model.summary()``

Usage:
    python examples/data_training/auto_tuning.py
"""

from autotimm import (
    AutoTrainer,
    ImageClassifier,
    ImageDataModule,
    LoggerConfig,
    LoggingConfig,
    TunerConfig,
)


def main():
    # Data - batch_size here is the initial value for tuning
    data = ImageDataModule(
        data_dir="./data",
        dataset_name="CIFAR10",
        image_size=224,
        batch_size=32,  # Starting batch size (scaled up when auto_batch_size=True)
        num_workers=4,
    )

    # ========================================================================
    # Option 1: LR finding only (recommended for most cases)
    # ========================================================================
    print("=" * 60)
    print("Option 1: Learning Rate Finding")
    print("=" * 60)

    trainer_lr = AutoTrainer(
        max_epochs=10,
        accelerator="auto",
        logger=[
            LoggerConfig(backend="tensorboard", params={"save_dir": "logs/lr_tuning"}),
        ],
        tuner_config=TunerConfig(
            auto_lr=True,
            auto_batch_size=False,
            lr_find_kwargs={
                "min_lr": 1e-7,
                "max_lr": 1.0,
                "num_training": 100,
                "mode": "exponential",  # "exponential" or "linear"
                "early_stop_threshold": 4.0,
            },
        ),
        checkpoint_monitor="val/accuracy",
        checkpoint_mode="max",
    )
    # To run LR finding only:
    # trainer_lr.fit(model, datamodule=data)

    # ========================================================================
    # Option 2: Batch size finding only
    # ========================================================================
    print("\n" + "=" * 60)
    print("Option 2: Batch Size Finding")
    print("=" * 60)

    trainer_bs = AutoTrainer(
        max_epochs=10,
        accelerator="auto",
        logger=[
            LoggerConfig(backend="tensorboard", params={"save_dir": "logs/bs_tuning"}),
        ],
        tuner_config=TunerConfig(
            auto_lr=False,
            auto_batch_size=True,
            batch_size_kwargs={
                "mode": "power",  # "power" (double until OOM) or "binsearch"
                "steps_per_trial": 3,
                "init_val": 16,
                "max_trials": 25,
            },
        ),
        checkpoint_monitor="val/accuracy",
        checkpoint_mode="max",
    )
    # To run batch size finding only:
    # trainer_bs.fit(model, datamodule=data)

    # ========================================================================
    # Option 3: Both LR and batch size finding (full auto-tuning)
    # ========================================================================
    print("\n" + "=" * 60)
    print("Option 3: Full Auto-Tuning (LR + Batch Size)")
    print("=" * 60)

    model = ImageClassifier(
        backbone="resnet18",
        num_classes=10,
        metrics="default",  # Accuracy + macro F1
        logging_config=LoggingConfig(
            log_learning_rate=True,
            log_gradient_norm=False,
        ),
        lr=1e-3,  # Initial LR -- updated automatically by LR finder
        scheduler="cosine",
        compile_model="auto",
    )

    print(model.summary()["formatted"])

    trainer_full = AutoTrainer(
        max_epochs=10,
        accelerator="auto",
        logger=[
            LoggerConfig(
                backend="tensorboard", params={"save_dir": "logs/full_tuning"}
            ),
        ],
        tuner_config=TunerConfig(
            auto_lr=True,
            auto_batch_size=True,
            lr_find_kwargs={
                "min_lr": 1e-6,
                "max_lr": 1.0,
                "num_training": 100,
            },
            batch_size_kwargs={
                "mode": "power",
                "init_val": 16,
            },
        ),
        checkpoint_monitor="val/accuracy",
        checkpoint_mode="max",
    )

    # Runs batch size finder first, then LR finder, then trains with tuned values
    trainer_full.fit(model, datamodule=data)
    trainer_full.test(model, datamodule=data)


if __name__ == "__main__":
    main()
