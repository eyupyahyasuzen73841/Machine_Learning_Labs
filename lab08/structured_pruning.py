import time
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from model import TeacherCNN, count_parameters

from train import (
    load_config,
    set_seed,
    get_dataloaders,
    train_one_epoch,
    evaluate,
    benchmark_latency
)


class StructuredCNN(nn.Module):

    def __init__(self, channels, num_classes=10):
        super().__init__()

        c1, c2, c3 = channels

        self.features = nn.Sequential(
            nn.Conv2d(1, c1, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(c1, c2, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(c2, c3, 3, padding=1),
            nn.ReLU()
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c3 * 7 * 7, 144),
            nn.ReLU(),
            nn.Linear(144, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def select_filters(layer, pruning_ratio):

    weights = layer.weight.detach()

    norms = torch.linalg.vector_norm(
        weights.flatten(1),
        ord=2,
        dim=1
    )

    total_filters = layer.out_channels

    remove_count = round(
        total_filters * pruning_ratio
    )

    keep_count = max(
        1, total_filters - remove_count
    )

    indices = torch.topk(
        norms, keep_count
    ).indices

    return indices.sort().values


def create_structured_model(teacher, ratio):

    old_conv1 = teacher.features[0]
    old_conv2 = teacher.features[3]
    old_conv3 = teacher.features[6]

    keep1 = select_filters(old_conv1, ratio)
    keep2 = select_filters(old_conv2, ratio)
    keep3 = select_filters(old_conv3, ratio)

    channels = [
        len(keep1),
        len(keep2),
        len(keep3)
    ]

    model = StructuredCNN(
        channels,
        num_classes=teacher.classifier[3].out_features
    ).to(old_conv1.weight.device)

    with torch.no_grad():

        model.features[0].weight.copy_(
            old_conv1.weight[keep1]
        )

        model.features[0].bias.copy_(
            old_conv1.bias[keep1]
        )

        model.features[3].weight.copy_(
            old_conv2.weight[keep2][:, keep1]
        )

        model.features[3].bias.copy_(
            old_conv2.bias[keep2]
        )

        model.features[6].weight.copy_(
            old_conv3.weight[keep3][:, keep2]
        )

        model.features[6].bias.copy_(
            old_conv3.bias[keep3]
        )

        # Transfer the corresponding classifier inputs.
        flattened_indices = (
            keep3[:, None] * 49
            + torch.arange(
                49, device=keep3.device
            )[None, :]
        ).flatten()

        model.classifier[1].weight.copy_(
            teacher.classifier[1].weight[
                :, flattened_indices
            ]
        )

        model.classifier[1].bias.copy_(
            teacher.classifier[1].bias
        )

        model.classifier[3].weight.copy_(
            teacher.classifier[3].weight
        )

        model.classifier[3].bias.copy_(
            teacher.classifier[3].bias
        )

    return model, channels


def run_experiment(config, ratio):

    set_seed(config["project"]["seed"])

    device = torch.device(
        config["training"]["device"]
    )

    results_dir = Path(config["paths"]["results"])
    checkpoints_dir = Path(
        config["paths"]["checkpoints"]
    )

    train_loader, test_loader = get_dataloaders(
        config
    )

    teacher = TeacherCNN(
        num_classes=config["model"]["num_classes"]
    ).to(device)

    teacher.load_state_dict(
        torch.load(
            checkpoints_dir / "teacher_baseline.pt",
            map_location=device,
            weights_only=True
        )
    )

    original_parameters = count_parameters(teacher)

    model, channels = create_structured_model(
        teacher, ratio
    )

    parameters = count_parameters(model)

    original_filters = 32 + 64 + 128
    remaining_filters = sum(channels)

    filter_reduction = (
        1 - remaining_filters / original_filters
    )

    parameter_reduction = (
        1 - parameters / original_parameters
    )

    criterion = nn.CrossEntropyLoss()

    initial_loss, initial_accuracy = evaluate(
        model, test_loader, criterion, device
    )

    print(
        f"\nStructured Pruning: {ratio:.0%}",
        flush=True
    )

    print("Original channels: [32, 64, 128]")
    print("Remaining channels:", channels)
    print("Remaining parameters:", parameters)

    print(
        f"Actual filter reduction: "
        f"{filter_reduction:.2%}"
    )

    print(
        f"Parameter reduction: "
        f"{parameter_reduction:.2%}"
    )

    print(
        f"Accuracy before fine-tuning: "
        f"{initial_accuracy:.4f}",
        flush=True
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["pruning"]["fine_tune_learning_rate"]
    )

    epochs = config["pruning"]["fine_tune_epochs"]

    history = []

    start_time = time.perf_counter()

    for epoch in range(1, epochs + 1):

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        test_loss, test_accuracy = evaluate(
            model,
            test_loader,
            criterion,
            device
        )

        history.append({
            "target_filter_reduction": ratio,
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "test_loss": test_loss,
            "test_accuracy": test_accuracy
        })

        print(
            f"Epoch {epoch}/{epochs} | "
            f"Train Accuracy: {train_accuracy:.4f} | "
            f"Test Accuracy: {test_accuracy:.4f}",
            flush=True
        )

    training_time = time.perf_counter() - start_time

    model_name = f"structured_{int(ratio * 100)}"

    model_path = checkpoints_dir / f"{model_name}.pt"

    torch.save(
        {
            "channels": channels,
            "state_dict": model.state_dict()
        },
        model_path
    )

    size_bytes = model_path.stat().st_size

    latency = benchmark_latency(model, config)

    summary = {
        "method": "structured",
        "target_filter_reduction": ratio,
        "actual_filter_reduction": filter_reduction,
        "parameter_reduction": parameter_reduction,
        "conv1_channels": channels[0],
        "conv2_channels": channels[1],
        "conv3_channels": channels[2],
        "original_parameters": original_parameters,
        "parameters": parameters,
        "accuracy_before_finetuning": initial_accuracy,
        "accuracy_after_finetuning": test_accuracy,
        "loss_before_finetuning": initial_loss,
        "loss_after_finetuning": test_loss,
        "accuracy_recovery": (
            test_accuracy - initial_accuracy
        ),
        "fine_tuning_epochs": epochs,
        "fine_tuning_time_seconds": training_time,
        "dense_size_bytes": size_bytes,
        "dense_size_mib": size_bytes / (1024 ** 2),
        **latency
    }

    pd.DataFrame([summary]).to_csv(
        results_dir / f"task2_{model_name}_summary.csv",
        index=False
    )

    print(
        f"Final accuracy: {test_accuracy:.4f}"
    )

    print(
        f"Model size: "
        f"{summary['dense_size_mib']:.4f} MiB"
    )

    print(
        f"Mean latency: "
        f"{latency['mean_latency_ms']:.4f} ms",
        flush=True
    )

    return summary, history


def save_plots(results, results_dir):

    baseline = pd.read_csv(
        results_dir / "task1_teacher_summary.csv"
    ).iloc[0]

    # Accuracy versus physically removed filters.
    plt.figure(figsize=(9, 6))

    plt.plot(
        results["actual_filter_reduction"] * 100,
        results["accuracy_before_finetuning"] * 100,
        marker="o",
        linestyle="--",
        label="Before Fine-Tuning"
    )

    plt.plot(
        results["actual_filter_reduction"] * 100,
        results["accuracy_after_finetuning"] * 100,
        marker="s",
        label="After Fine-Tuning"
    )

    plt.axhline(
        baseline["final_test_accuracy"] * 100,
        linestyle=":",
        label="Teacher Baseline"
    )

    plt.xlabel("Removed Filters (%)")
    plt.ylabel("Test Accuracy (%)")
    plt.title("Structured Pruning: Accuracy vs Filter Reduction")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        results_dir / "task2_structured_accuracy.png",
        dpi=200
    )

    plt.close()

    # Compare physical parameter counts.
    labels = ["Baseline"] + [
        f"{ratio:.0%}"
        for ratio in results["target_filter_reduction"]
    ]

    parameters = [baseline["parameters"]] + (
        results["parameters"].tolist()
    )

    plt.figure(figsize=(9, 6))

    plt.bar(labels, parameters)

    plt.xlabel("Structured Pruning Target")
    plt.ylabel("Number of Parameters")
    plt.title("Physical Parameter Reduction")
    plt.tight_layout()

    plt.savefig(
        results_dir / "task2_structured_parameters.png",
        dpi=200
    )

    plt.close()

    # Compare measured CPU inference latency.
    latencies = [baseline["mean_latency_ms"]] + (
        results["mean_latency_ms"].tolist()
    )

    plt.figure(figsize=(9, 6))

    plt.bar(labels, latencies)

    plt.xlabel("Structured Pruning Target")
    plt.ylabel("Mean CPU Latency (ms)")
    plt.title("Structured Pruning and CPU Latency")
    plt.tight_layout()

    plt.savefig(
        results_dir / "task2_structured_latency.png",
        dpi=200
    )

    plt.close()


def main():

    config = load_config()

    results_dir = Path(config["paths"]["results"])

    summaries = []
    histories = []

    print(
        "Starting structured pruning study...",
        flush=True
    )

    for ratio in config["pruning"]["structured_levels"]:

        summary, history = run_experiment(
            config, ratio
        )

        summaries.append(summary)
        histories.extend(history)

    results = pd.DataFrame(summaries)

    results.to_csv(
        results_dir / "task2_structured_results.csv",
        index=False
    )

    pd.DataFrame(histories).to_csv(
        results_dir / "task2_structured_history.csv",
        index=False
    )

    save_plots(results, results_dir)

    print("\nStructured Pruning Results:")

    print(
        results[[
            "target_filter_reduction",
            "actual_filter_reduction",
            "parameter_reduction",
            "parameters",
            "accuracy_before_finetuning",
            "accuracy_after_finetuning",
            "dense_size_mib",
            "mean_latency_ms"
        ]].to_string(index=False)
    )

    print(
        "\nStructured pruning study "
        "completed successfully."
    )


if __name__ == "__main__":
    main()