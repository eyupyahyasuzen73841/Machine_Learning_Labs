from pathlib import Path
import random
import time
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.optim import Adam
from sklearn.metrics import f1_score
from tqdm import tqdm

from model import build_model, get_device
from data_pipeline import get_dataloaders

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"

RESULTS_DIR.mkdir(exist_ok=True)
CHECKPOINT_DIR.mkdir(exist_ok=True)

SEED = 42
EPOCHS = 10
BATCH_SIZE = 32
BACKBONE_LR = 0.0001
CLASSIFIER_LR = 0.001


def set_seed():

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def run_epoch(
    model,
    loader,
    criterion,
    device,
    optimizer=None
):

    training = optimizer is not None

    model.train(training)

    total_loss = 0.0
    predictions = []
    targets = []

    progress = tqdm(
        loader,
        desc="Training" if training else "Validation",
        leave=False
    )

    with torch.set_grad_enabled(training):

        for images, labels in progress:

            images = images.to(device)
            labels = labels.to(device)

            if training:
                optimizer.zero_grad(set_to_none=True)

            outputs = model(images)
            loss = criterion(outputs, labels)

            if training:

                loss.backward()
                optimizer.step()

            total_loss += loss.item() * labels.size(0)

            predicted = outputs.argmax(dim=1)

            predictions.extend(
                predicted.detach().cpu().tolist()
            )

            targets.extend(
                labels.detach().cpu().tolist()
            )

            progress.set_postfix(
                loss=f"{loss.item():.4f}"
            )

    predictions = np.array(predictions)
    targets = np.array(targets)

    accuracy = float(
        (predictions == targets).mean()
    )

    macro_f1 = float(
        f1_score(
            targets,
            predictions,
            labels=list(range(25)),
            average="macro",
            zero_division=0
        )
    )

    return {
        "loss": total_loss / len(loader.dataset),
        "accuracy": accuracy,
        "macro_f1": macro_f1
    }


def main():

    set_seed()

    torch.set_num_threads(4)

    device = get_device()

    train_loader, val_loader, _, classes = (
        get_dataloaders(BATCH_SIZE)
    )

    model = build_model(
        num_classes=len(classes),
        pretrained=True
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = Adam([
        {
            "params": model.features.parameters(),
            "lr": BACKBONE_LR
        },
        {
            "params": model.classifier.parameters(),
            "lr": CLASSIFIER_LR
        }
    ])

    history = []
    best_accuracy = -1.0
    best_epoch = 0

    print("========== BASELINE TRAINING ==========")
    print(f"Device: {device}")
    print(f"Epochs: {EPOCHS}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    print(f"Number of classes: {len(classes)}")

    training_start = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):

        epoch_start = time.perf_counter()

        print(f"\n========== EPOCH {epoch}/{EPOCHS} ==========")

        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer
        )

        val_metrics = run_epoch(
            model,
            val_loader,
            criterion,
            device
        )

        epoch_time = (
            time.perf_counter() - epoch_start
        )

        record = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "epoch_time_seconds": epoch_time
        }

        history.append(record)

        pd.DataFrame(history).to_csv(
            RESULTS_DIR / "training_history.csv",
            index=False
        )

        print(f"Train loss: {train_metrics['loss']:.4f}")
        print(f"Train accuracy: {train_metrics['accuracy']:.2%}")
        print(f"Validation loss: {val_metrics['loss']:.4f}")
        print(f"Validation accuracy: {val_metrics['accuracy']:.2%}")
        print(f"Validation macro F1: {val_metrics['macro_f1']:.4f}")
        print(f"Epoch time: {epoch_time:.2f} seconds")

        if val_metrics["accuracy"] > best_accuracy:

            best_accuracy = val_metrics["accuracy"]
            best_epoch = epoch

            torch.save({
                "model_state_dict": {
                    key: value.detach().cpu()
                    for key, value in model.state_dict().items()
                },
                "architecture": "MobileNetV3-Small",
                "classes": classes,
                "epoch": epoch,
                "validation_accuracy": best_accuracy,
                "validation_macro_f1": val_metrics["macro_f1"]
            }, CHECKPOINT_DIR / "food_baseline.pt")

            print("Best model saved.")

    total_time = (
        time.perf_counter() - training_start
    )

    df = pd.DataFrame(history)

    plt.figure(figsize=(10, 6))

    plt.plot(
        df["epoch"],
        df["train_loss"],
        marker="o",
        label="Training Loss"
    )

    plt.plot(
        df["epoch"],
        df["val_loss"],
        marker="o",
        label="Validation Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Baseline Training and Validation Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "training_loss.png",
        dpi=150
    )

    plt.close()

    plt.figure(figsize=(10, 6))

    plt.plot(
        df["epoch"],
        df["train_accuracy"] * 100,
        marker="o",
        label="Training Accuracy"
    )

    plt.plot(
        df["epoch"],
        df["val_accuracy"] * 100,
        marker="o",
        label="Validation Accuracy"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Baseline Model Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "training_accuracy.png",
        dpi=150
    )

    plt.close()

    model_path = CHECKPOINT_DIR / "food_baseline.pt"

    summary = {
        "architecture": "MobileNetV3-Small",
        "pretrained_weights": "IMAGENET1K_V1",
        "device": str(device),
        "seed": SEED,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "optimizer": "Adam",
        "backbone_learning_rate": BACKBONE_LR,
        "classifier_learning_rate": CLASSIFIER_LR,
        "loss_function": "CrossEntropyLoss",
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_accuracy,
        "total_training_time_seconds": total_time,
        "model_size_mb": model_path.stat().st_size / 1_000_000,
        "test_evaluation": "pending"
    }

    with open(
        RESULTS_DIR / "training_summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    print("\n========== TRAINING COMPLETED ==========")
    print(json.dumps(summary, indent=4))
    print("\nBest baseline model saved successfully.")


if __name__ == "__main__":
    main()