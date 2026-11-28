import random
import platform
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from model import StudentCNN, count_parameters

from train import (
    load_config,
    set_seed,
    benchmark_latency
)

from storage_latency import (
    collect_models,
    load_teacher_model,
    load_structured_model,
    weight_statistics
)


def count_operations(model):

    operations = {
        "dense_macs": 0,
        "nonzero_macs": 0
    }

    hooks = []

    def conv_hook(module, inputs, output):

        output_height = output.shape[-2]
        output_width = output.shape[-1]

        positions = output_height * output_width

        operations["dense_macs"] += (
            module.weight.numel() * positions
        )

        operations["nonzero_macs"] += (
            torch.count_nonzero(
                module.weight
            ).item() * positions
        )

    def linear_hook(module, inputs, output):

        operations["dense_macs"] += (
            module.weight.numel()
        )

        operations["nonzero_macs"] += (
            torch.count_nonzero(
                module.weight
            ).item()
        )

    for module in model.modules():

        if isinstance(module, nn.Conv2d):

            hooks.append(
                module.register_forward_hook(
                    conv_hook
                )
            )

        elif isinstance(module, nn.Linear):

            hooks.append(
                module.register_forward_hook(
                    linear_hook
                )
            )

    try:

        model.eval()

        with torch.inference_mode():

            model(
                torch.zeros(1, 1, 28, 28)
            )

    finally:

        for hook in hooks:
            hook.remove()

    return operations


def load_student(path, config):

    model = StudentCNN(
        num_classes=config["model"]["num_classes"]
    )

    model.load_state_dict(
        torch.load(
            path,
            map_location="cpu",
            weights_only=True
        )
    )

    return model.eval()


def collect_accuracy_results(results_dir):

    baseline = pd.read_csv(
        results_dir / "task1_teacher_summary.csv"
    ).iloc[0]

    unstructured = pd.read_csv(
        results_dir / "task2_unstructured_results.csv"
    )

    structured = pd.read_csv(
        results_dir / "task2_structured_results.csv"
    )

    students = pd.read_csv(
        results_dir / "task4_distillation_results.csv"
    )

    accuracy = {
        "teacher_baseline": {
            "test_accuracy": baseline["final_test_accuracy"],
            "training_time_seconds": baseline["training_time_seconds"],
            "epochs": int(baseline["epochs"])
        }
    }

    for _, row in unstructured.iterrows():

        name = (
            f"{row['method']}_"
            f"{round(row['target_sparsity'] * 100)}"
        )

        accuracy[name] = {
            "test_accuracy": row["accuracy_after_finetuning"],
            "training_time_seconds": row["fine_tuning_time_seconds"],
            "epochs": int(row["fine_tuning_epochs"])
        }

    for _, row in structured.iterrows():

        name = (
            "structured_"
            f"{round(row['target_filter_reduction'] * 100)}"
        )

        accuracy[name] = {
            "test_accuracy": row["accuracy_after_finetuning"],
            "training_time_seconds": row["fine_tuning_time_seconds"],
            "epochs": int(row["fine_tuning_epochs"])
        }

    for _, row in students.iterrows():

        if row["method"] == "teacher":
            continue

        accuracy[row["model"]] = {
            "test_accuracy": row["final_test_accuracy"],
            "training_time_seconds": row["training_time_seconds"],
            "epochs": int(row["epochs"])
        }

    return accuracy


def benchmark_all_models(models, config):

    records = []

    for round_number in range(1, 4):

        names = list(models.keys())

        random.Random(
            config["project"]["seed"] + round_number
        ).shuffle(names)

        print(
            f"\nBenchmark round {round_number}/3",
            flush=True
        )

        for name in names:

            set_seed(config["project"]["seed"])

            latency = benchmark_latency(
                models[name], config
            )

            records.append({
                "model": name,
                "round": round_number,
                **latency
            })

            print(
                f"{name}: "
                f"{latency['median_latency_ms']:.4f} ms",
                flush=True
            )

    return pd.DataFrame(records)


def save_plots(results, results_dir):

    colors = {
        "baseline": "black",
        "global": "royalblue",
        "layerwise": "darkorange",
        "structured": "seagreen",
        "student": "purple"
    }

    # Accuracy versus measured inference latency.
    plt.figure(figsize=(11, 7))

    for method, group in results.groupby("method"):

        plt.scatter(
            group["median_latency_ms"],
            group["test_accuracy"] * 100,
            s=75,
            color=colors.get(method, "gray"),
            label=method.capitalize()
        )

    important = [
        "teacher_baseline",
        "global_90",
        "global_95",
        "structured_25",
        "structured_50",
        "student_plain",
        "student_distilled"
    ]

    for _, row in results.iterrows():

        if row["model"] in important:

            plt.annotate(
                row["model"],
                (
                    row["median_latency_ms"],
                    row["test_accuracy"] * 100
                ),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=8
            )

    plt.xlabel("Median CPU Latency (ms)")
    plt.ylabel("Test Accuracy (%)")
    plt.title("Accuracy vs Inference Latency")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        results_dir / "task5_accuracy_latency.png",
        dpi=200
    )

    plt.close()

    # Accuracy versus storage.
    plt.figure(figsize=(11, 7))

    for method, group in results.groupby("method"):

        plt.scatter(
            group["best_storage_mib"],
            group["test_accuracy"] * 100,
            s=75,
            color=colors.get(method, "gray"),
            label=method.capitalize()
        )

    for _, row in results.iterrows():

        if row["model"] in important:

            plt.annotate(
                row["model"],
                (
                    row["best_storage_mib"],
                    row["test_accuracy"] * 100
                ),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=8
            )

    plt.xlabel("Smallest Available Storage Size (MiB)")
    plt.ylabel("Test Accuracy (%)")
    plt.title("Accuracy vs Storage Size")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        results_dir / "task5_accuracy_size.png",
        dpi=200
    )

    plt.close()

    # Dense and theoretical nonzero MAC counts.
    plt.figure(figsize=(15, 7))

    x = list(range(len(results)))

    plt.bar(
        [i - 0.2 for i in x],
        results["dense_macs"] / 1_000_000,
        width=0.4,
        label="Dense MACs"
    )

    plt.bar(
        [i + 0.2 for i in x],
        results["nonzero_macs"] / 1_000_000,
        width=0.4,
        label="Theoretical Nonzero MACs"
    )

    plt.xticks(
        x,
        results["model"],
        rotation=60,
        ha="right"
    )

    plt.ylabel("MACs (Millions)")
    plt.title("Compute Efficiency Comparison")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        results_dir / "task5_compute_comparison.png",
        dpi=200
    )

    plt.close()

    # Normalized latency-based energy proxy.
    plt.figure(figsize=(15, 7))

    plt.bar(
        results["model"],
        results["relative_energy_proxy"]
    )

    plt.axhline(
        1.0,
        linestyle="--",
        color="black",
        label="Teacher Baseline"
    )

    plt.xticks(rotation=60, ha="right")
    plt.ylabel("Relative Energy Proxy")
    plt.title("Energy Proxy - Not Measured Energy")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        results_dir / "task5_energy_proxy.png",
        dpi=200
    )

    plt.close()

    # Overall measured speedup.
    plt.figure(figsize=(15, 7))

    plt.bar(
        results["model"],
        results["speedup_vs_teacher"]
    )

    plt.axhline(
        1.0,
        linestyle="--",
        color="black"
    )

    plt.xticks(rotation=60, ha="right")
    plt.ylabel("Speedup (x)")
    plt.title("Final CPU Speedup Comparison")
    plt.tight_layout()

    plt.savefig(
        results_dir / "task5_speedup.png",
        dpi=200
    )

    plt.close()


def main():

    config = load_config()

    set_seed(config["project"]["seed"])

    results_dir = Path(
        config["paths"]["results"]
    )

    checkpoints_dir = Path(
        config["paths"]["checkpoints"]
    )

    accuracy_results = collect_accuracy_results(
        results_dir
    )

    storage_results = pd.read_csv(
        results_dir / "task3_storage_latency_results.csv"
    ).set_index("model")

    specifications = collect_models(config)

    for method in ["plain", "distilled"]:

        name = f"student_{method}"

        specifications.append({
            "name": name,
            "method": "student",
            "target_ratio": 0.0,
            "path": checkpoints_dir / f"{name}.pt"
        })

    models = {}
    summaries = []

    print(
        "Starting final efficiency comparison...",
        flush=True
    )

    for spec in specifications:

        name = spec["name"]
        method = spec["method"]

        print(
            f"Preparing {name}",
            flush=True
        )

        if method == "student":

            model = load_student(
                spec["path"], config
            )

        elif method == "structured":

            model = load_structured_model(
                spec["path"], config
            )

        else:

            model = load_teacher_model(
                spec["path"], config
            )

        models[name] = model

        operations = count_operations(model)

        statistics = weight_statistics(model)

        dense_size = (
            spec["path"].stat().st_size
            / (1024 ** 2)
        )

        sparse_size = None

        if name in storage_results.index:

            sparse_size = float(
                storage_results.loc[
                    name, "sparse_size_mib"
                ]
            )

        best_storage = dense_size

        if sparse_size is not None:

            best_storage = min(
                dense_size, sparse_size
            )

        metrics = accuracy_results[name]

        summaries.append({
            "model": name,
            "method": method,
            "target_ratio": spec["target_ratio"],

            # Data efficiency
            "dataset": "Fashion-MNIST",
            "training_samples": 60000,
            "test_samples": 10000,
            "stage_epochs": metrics["epochs"],
            "test_accuracy": metrics["test_accuracy"],
            "stage_training_time_seconds": metrics[
                "training_time_seconds"
            ],

            # Model efficiency
            "parameters": count_parameters(model),
            "nonzero_parameters": sum(
                torch.count_nonzero(p).item()
                for p in model.parameters()
            ),
            **statistics,
            "dense_size_mib": dense_size,
            "sparse_size_mib": sparse_size,
            "best_storage_mib": best_storage,

            # Compute efficiency
            **operations,
            "dense_flops_approx": (
                operations["dense_macs"] * 2
            ),
            "nonzero_flops_approx": (
                operations["nonzero_macs"] * 2
            )
        })

    benchmarks = benchmark_all_models(
        models, config
    )

    benchmarks.to_csv(
        results_dir / "task5_benchmark_rounds.csv",
        index=False
    )

    aggregated = benchmarks.groupby(
        "model", as_index=False
    ).agg(
        mean_latency_ms=(
            "mean_latency_ms", "mean"
        ),
        median_latency_ms=(
            "median_latency_ms", "median"
        ),
        p95_latency_ms=(
            "p95_latency_ms", "mean"
        ),
        round_median_std_ms=(
            "median_latency_ms", "std"
        )
    )

    results = pd.DataFrame(
        summaries
    ).merge(
        aggregated,
        on="model",
        sort=False
    )

    baseline = results[
        results["model"] == "teacher_baseline"
    ].iloc[0]

    results["accuracy_change_pp"] = (
        results["test_accuracy"]
        - baseline["test_accuracy"]
    ) * 100

    results["parameter_reduction"] = (
        1 - results["parameters"]
        / baseline["parameters"]
    )

    results["storage_reduction"] = (
        1 - results["best_storage_mib"]
        / baseline["dense_size_mib"]
    )

    results["dense_compute_reduction"] = (
        1 - results["dense_macs"]
        / baseline["dense_macs"]
    )

    results["speedup_vs_teacher"] = (
        baseline["median_latency_ms"]
        / results["median_latency_ms"]
    )

    # Energy proxy assuming equal average power.
    # This is not a physical energy measurement.
    results["relative_energy_proxy"] = (
        results["median_latency_ms"]
        / baseline["median_latency_ms"]
    )

    results["energy_proxy_reduction"] = (
        1 - results["relative_energy_proxy"]
    )

    results["energy_measured"] = False

    results.to_csv(
        results_dir / "task5_efficiency_comparison.csv",
        index=False
    )

    # Create a compact table grouped by efficiency pillars.
    columns = [
        "model",
        "training_samples",
        "stage_epochs",
        "test_accuracy",
        "accuracy_change_pp",
        "parameters",
        "nonzero_parameters",
        "weight_sparsity",
        "dense_size_mib",
        "sparse_size_mib",
        "best_storage_mib",
        "dense_macs",
        "nonzero_macs",
        "dense_flops_approx",
        "median_latency_ms",
        "speedup_vs_teacher",
        "relative_energy_proxy",
        "energy_proxy_reduction"
    ]

    results[columns].to_csv(
        results_dir / "task5_final_comparison.csv",
        index=False
    )

    save_plots(results, results_dir)

    environment = (
        f"Platform: {platform.platform()}\n"
        f"Architecture: {platform.machine()}\n"
        f"Python: {platform.python_version()}\n"
        f"PyTorch: {torch.__version__}\n"
        f"Benchmark threads: "
        f"{config['benchmark']['num_threads']}\n"
        "Benchmark rounds: 3\n"
        "MACs: Conv2d and Linear operations only.\n"
        "FLOPs: Approx. 2 operations per MAC.\n"
        "Nonzero MACs: Theoretical sparse compute.\n"
        "Energy: Normalized latency proxy under "
        "an equal-power assumption.\n"
        "Actual energy consumption was not measured.\n"
        "Training time and epochs describe each "
        "training or fine-tuning stage, not full "
        "end-to-end training cost.\n"
    )

    (
        results_dir / "task5_environment.txt"
    ).write_text(
        environment,
        encoding="utf-8"
    )

    print("\nFinal Efficiency Comparison:")

    print(
        results[[
            "model",
            "test_accuracy",
            "parameters",
            "best_storage_mib",
            "dense_macs",
            "median_latency_ms",
            "speedup_vs_teacher",
            "relative_energy_proxy"
        ]].to_string(index=False)
    )

    highest_accuracy = results.loc[
        results["test_accuracy"].idxmax()
    ]

    fastest_model = results.loc[
        results["median_latency_ms"].idxmin()
    ]

    smallest_model = results.loc[
        results["best_storage_mib"].idxmin()
    ]

    print("\nHighest observed test accuracy:")

    print(
        highest_accuracy["model"],
        f"{highest_accuracy['test_accuracy']:.4%}"
    )

    print("\nFastest measured model:")

    print(
        fastest_model["model"],
        f"{fastest_model['median_latency_ms']:.4f} ms"
    )

    print("\nSmallest available model:")

    print(
        smallest_model["model"],
        f"{smallest_model['best_storage_mib']:.4f} MiB"
    )

    print("\nTotal models compared:", len(results))

    print(
        "Final efficiency comparison "
        "completed successfully."
    )


if __name__ == "__main__":
    main()