import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import yaml

from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from model import TeacherCNN, count_parameters


def load_config():
    with open("config.yaml", "r") as file:
        return yaml.safe_load(file)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def get_dataloaders(config):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    train_dataset = datasets.FashionMNIST(
        root=config["data"]["root"],
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = datasets.FashionMNIST(
        root=config["data"]["root"],
        train=False,
        download=True,
        transform=transform
    )

    generator = torch.Generator()
    generator.manual_seed(config["project"]["seed"])

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["data"]["batch_size"],
        shuffle=True,
        num_workers=config["data"]["num_workers"],
        generator=generator
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config["data"]["batch_size"],
        shuffle=False,
        num_workers=config["data"]["num_workers"]
    )

    return train_loader, test_loader


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


def evaluate(model, loader, criterion, device):
    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


def benchmark_latency(model, config):
    model = model.to("cpu").eval()

    previous_threads = torch.get_num_threads()

    torch.set_num_threads(
        config["benchmark"]["num_threads"]
    )

    dummy_input = torch.randn(
        config["benchmark"]["batch_size"],
        1, 28, 28
    )

    times = []

    try:
        with torch.inference_mode():
            for _ in range(
                config["benchmark"]["warmup_iterations"]
            ):
                model(dummy_input)

            for _ in range(
                config["benchmark"]["measurement_iterations"]
            ):
                start = time.perf_counter()
                model(dummy_input)
                end = time.perf_counter()

                times.append((end - start) * 1000)

    finally:
        torch.set_num_threads(previous_threads)

    return {
        "mean_latency_ms": float(np.mean(times)),
        "median_latency_ms": float(np.median(times)),
        "p95_latency_ms": float(np.percentile(times, 95))
    }


def save_training_plots(history, results_dir):
    plt.figure(figsize=(8, 5))

    plt.plot(
        history["epoch"],
        history["train_accuracy"],
        label="Training Accuracy"
    )

    plt.plot(
        history["epoch"],
        history["test_accuracy"],
        label="Test Accuracy"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Teacher CNN Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        results_dir / "task1_teacher_accuracy.png",
        dpi=200
    )

    plt.close()

    plt.figure(figsize=(8, 5))

    plt.plot(
        history["epoch"],
        history["train_loss"],
        label="Training Loss"
    )

    plt.plot(
        history["epoch"],
        history["test_loss"],
        label="Test Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Teacher CNN Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        results_dir / "task1_teacher_loss.png",
        dpi=200
    )

    plt.close()


def main():
    config = load_config()

    set_seed(config["project"]["seed"])

    device = torch.device(config["training"]["device"])

    results_dir = Path(config["paths"]["results"])
    checkpoints_dir = Path(config["paths"]["checkpoints"])

    results_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    train_loader, test_loader = get_dataloaders(config)

    model = TeacherCNN(
        num_classes=config["model"]["num_classes"]
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["training"]["learning_rate"]
    )

    epochs = config["training"]["baseline_epochs"]

    history = []
    training_start = time.perf_counter()

    print("Training Teacher CNN...")
    print("Device:", device)
    print("Parameters:", count_parameters(model))
    print("Training samples:", len(train_loader.dataset))
    print("Test samples:", len(test_loader.dataset))

    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()

        train_loss, train_accuracy = train_one_epoch(
            model, train_loader, criterion,
            optimizer, device
        )

        test_loss, test_accuracy = evaluate(
            model, test_loader, criterion, device
        )

        epoch_time = time.perf_counter() - epoch_start

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "test_loss": test_loss,
            "test_accuracy": test_accuracy,
            "epoch_time_seconds": epoch_time
        })

        print(
            f"Epoch {epoch}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Accuracy: {train_accuracy:.4f} | "
            f"Test Loss: {test_loss:.4f} | "
            f"Test Accuracy: {test_accuracy:.4f} | "
            f"Time: {epoch_time:.2f}s"
        )

    training_time = time.perf_counter() - training_start

    history = pd.DataFrame(history)

    history.to_csv(
        results_dir / "task1_teacher_history.csv",
        index=False
    )

    model_path = checkpoints_dir / "teacher_baseline.pt"

    torch.save(model.state_dict(), model_path)

    size_bytes = model_path.stat().st_size

    latency = benchmark_latency(model, config)

    summary = {
        "model": "TeacherCNN",
        "parameters": count_parameters(model),
        "epochs": epochs,
        "final_train_accuracy": train_accuracy,
        "final_test_accuracy": test_accuracy,
        "final_test_loss": test_loss,
        "model_size_bytes": size_bytes,
        "model_size_mib": size_bytes / (1024 ** 2),
        "training_time_seconds": training_time,
        **latency
    }

    summary_df = pd.DataFrame([summary])

    summary_df.to_csv(
        results_dir / "task1_teacher_summary.csv",
        index=False
    )

    save_training_plots(history, results_dir)

    print("\nTeacher Baseline Results:")
    print(summary_df.to_string(index=False))

    print("\nModel saved to:", model_path)
    print("Baseline training completed successfully.")


if __name__ == "__main__":
    main()