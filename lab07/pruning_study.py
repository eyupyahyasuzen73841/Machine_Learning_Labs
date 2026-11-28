import time
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune

from model import TeacherCNN, count_parameters

from train import (
    load_config,
    set_seed,
    get_dataloaders,
    train_one_epoch,
    evaluate,
    benchmark_latency
)


def get_prunable_layers(model):
    return [
        (module, "weight")
        for module in model.modules()
        if isinstance(module, (nn.Conv2d, nn.Linear))
    ]


def calculate_sparsity(model):
    total_weights = 0
    zero_weights = 0

    for module, name in get_prunable_layers(model):
        if hasattr(module, "weight_mask"):
            weight = (
                module.weight_orig.detach()
                * module.weight_mask
            )
        else:
            weight = getattr(module, name).detach()

        total_weights += weight.numel()
        zero_weights += (weight == 0).sum().item()

    return zero_weights / total_weights


def apply_pruning(model, method, sparsity):
    layers = get_prunable_layers(model)

    if method == "global":
        prune.global_unstructured(
            layers,
            pruning_method=prune.L1Unstructured,
            amount=sparsity
        )

    elif method == "layerwise":
        for module, name in layers:
            prune.l1_unstructured(
                module,
                name=name,
                amount=sparsity
            )

    else:
        raise ValueError(f"Unknown method: {method}")


def remove_pruning_masks(model):
    for module, name in get_prunable_layers(model):
        if hasattr(module, "weight_mask"):
            prune.remove(module, name)


def run_experiment(config, method, target_sparsity):
    set_seed(config["project"]["seed"])

    device = torch.device(
        config["training"]["device"]
    )

    results_dir = Path(config["paths"]["results"])
    checkpoints_dir = Path(config["paths"]["checkpoints"])

    train_loader, test_loader = get_dataloaders(config)

    model = TeacherCNN(
        num_classes=config["model"]["num_classes"]
    ).to(device)

    baseline_path = checkpoints_dir / "teacher_baseline.pt"

    model.load_state_dict(
        torch.load(
            baseline_path,
            map_location=device,
            weights_only=True
        )
    )

    criterion = nn.CrossEntropyLoss()

    print(
        f"\nMethod: {method} | "
        f"Target sparsity: {target_sparsity:.0%}",
        flush=True
    )

    apply_pruning(model, method, target_sparsity)

    actual_sparsity = calculate_sparsity(model)

    initial_loss, initial_accuracy = evaluate(
        model, test_loader, criterion, device
    )

    print(
        f"Actual sparsity: {actual_sparsity:.4%}"
    )

    print(
        f"Accuracy before fine-tuning: "
        f"{initial_accuracy:.4f}"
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

        current_sparsity = calculate_sparsity(model)

        history.append({
            "method": method,
            "target_sparsity": target_sparsity,
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "test_loss": test_loss,
            "test_accuracy": test_accuracy,
            "actual_sparsity": current_sparsity
        })

        print(
            f"Epoch {epoch}/{epochs} | "
            f"Train Accuracy: {train_accuracy:.4f} | "
            f"Test Accuracy: {test_accuracy:.4f} | "
            f"Sparsity: {current_sparsity:.4%}",
            flush=True
        )

    fine_tuning_time = time.perf_counter() - start_time

    # Convert masked weights into ordinary dense tensors.
    remove_pruning_masks(model)

    final_sparsity = calculate_sparsity(model)

    final_loss, final_accuracy = evaluate(
        model,
        test_loader,
        criterion,
        device
    )

    model_name = (
        f"{method}_{int(target_sparsity * 100)}"
    )

    model_path = checkpoints_dir / f"{model_name}.pt"

    torch.save(model.state_dict(), model_path)

    size_bytes = model_path.stat().st_size

    latency = benchmark_latency(model, config)

    summary = {
        "method": method,
        "target_sparsity": target_sparsity,
        "actual_sparsity": final_sparsity,
        "parameters": count_parameters(model),
        "accuracy_before_finetuning": initial_accuracy,
        "accuracy_after_finetuning": final_accuracy,
        "loss_before_finetuning": initial_loss,
        "loss_after_finetuning": final_loss,
        "accuracy_recovery": final_accuracy - initial_accuracy,
        "fine_tuning_epochs": epochs,
        "fine_tuning_time_seconds": fine_tuning_time,
        "dense_size_bytes": size_bytes,
        "dense_size_mib": size_bytes / (1024 ** 2),
        **latency
    }

    pd.DataFrame([summary]).to_csv(
        results_dir / f"task2_{model_name}_summary.csv",
        index=False
    )

    print(
        f"Final accuracy: {final_accuracy:.4f}"
    )

    print(
        f"Mean latency: "
        f"{latency['mean_latency_ms']:.4f} ms"
    )

    return summary, history


def save_plots(results, results_dir):

    plt.figure(figsize=(9, 6))

    for method in ["global", "layerwise"]:

        subset = results[
            results["method"] == method
        ].sort_values("actual_sparsity")

        plt.plot(
            subset["actual_sparsity"] * 100,
            subset["accuracy_after_finetuning"] * 100,
            marker="o",
            label=method.capitalize()
        )

    plt.xlabel("Actual Weight Sparsity (%)")
    plt.ylabel("Test Accuracy (%)")
    plt.title("Accuracy vs Unstructured Sparsity")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        results_dir / "task2_unstructured_accuracy.png",
        dpi=200
    )

    plt.close()

    plt.figure(figsize=(10, 6))

    for method in ["global", "layerwise"]:

        subset = results[
            results["method"] == method
        ].sort_values("actual_sparsity")

        plt.plot(
            subset["actual_sparsity"] * 100,
            subset["accuracy_before_finetuning"] * 100,
            marker="o",
            linestyle="--",
            label=f"{method}: before fine-tuning"
        )

        plt.plot(
            subset["actual_sparsity"] * 100,
            subset["accuracy_after_finetuning"] * 100,
            marker="s",
            label=f"{method}: after fine-tuning"
        )

    plt.xlabel("Actual Weight Sparsity (%)")
    plt.ylabel("Test Accuracy (%)")
    plt.title("Accuracy Recovery After Fine-Tuning")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        results_dir / "task2_accuracy_recovery.png",
        dpi=200
    )

    plt.close()

    plt.figure(figsize=(9, 6))

    for method in ["global", "layerwise"]:

        subset = results[
            results["method"] == method
        ].sort_values("actual_sparsity")

        plt.plot(
            subset["actual_sparsity"] * 100,
            subset["mean_latency_ms"],
            marker="o",
            label=method.capitalize()
        )

    plt.xlabel("Actual Weight Sparsity (%)")
    plt.ylabel("Mean CPU Latency (ms)")
    plt.title("Unstructured Pruning and CPU Latency")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        results_dir / "task2_unstructured_latency.png",
        dpi=200
    )

    plt.close()


def main():

    config = load_config()

    results_dir = Path(config["paths"]["results"])
    checkpoints_dir = Path(config["paths"]["checkpoints"])

    results_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    histories = []

    print("Starting unstructured pruning study...")

    for method in ["global", "layerwise"]:

        for sparsity in config["pruning"]["sparsity_levels"]:

            summary, history = run_experiment(
                config,
                method,
                sparsity
            )

            summaries.append(summary)
            histories.extend(history)

    results = pd.DataFrame(summaries)

    results.to_csv(
        results_dir / "task2_unstructured_results.csv",
        index=False
    )

    pd.DataFrame(histories).to_csv(
        results_dir / "task2_unstructured_history.csv",
        index=False
    )

    save_plots(results, results_dir)

    print("\nUnstructured Pruning Results:")

    print(
        results[[
            "method",
            "target_sparsity",
            "actual_sparsity",
            "accuracy_before_finetuning",
            "accuracy_after_finetuning",
            "dense_size_mib",
            "mean_latency_ms"
        ]].to_string(index=False)
    )

    print(
        "\nUnstructured pruning study "
        "completed successfully."
    )


if __name__ == "__main__":
    main()