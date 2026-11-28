import random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from model import TeacherCNN, count_parameters
from structured_pruning import StructuredCNN

from train import (
    load_config,
    set_seed,
    benchmark_latency
)


def load_teacher_model(path, config):

    model = TeacherCNN(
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


def load_structured_model(path, config):

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    model = StructuredCNN(
        channels=checkpoint["channels"],
        num_classes=config["model"]["num_classes"]
    )

    model.load_state_dict(
        checkpoint["state_dict"]
    )

    return model.eval()


def create_sparse_state_dict(model):

    sparse_state = {}

    for name, tensor in model.state_dict().items():

        tensor = tensor.detach().cpu()

        if tensor.ndim >= 2 and name.endswith("weight"):

            # Flatten convolutional weights into matrices.
            matrix = tensor.reshape(
                tensor.shape[0], -1
            )

            sparse_matrix = matrix.to_sparse_csr()

            sparse_state[name] = {
                "format": "csr",
                "shape": list(tensor.shape),
                "crow_indices": sparse_matrix.crow_indices(),
                "col_indices": sparse_matrix.col_indices(),
                "values": sparse_matrix.values()
            }

        else:

            sparse_state[name] = {
                "format": "dense",
                "tensor": tensor
            }

    return sparse_state


def restore_sparse_state_dict(sparse_state):

    restored = {}

    for name, item in sparse_state.items():

        if item["format"] == "csr":

            shape = item["shape"]

            columns = int(np.prod(shape[1:]))

            matrix = torch.sparse_csr_tensor(
                item["crow_indices"],
                item["col_indices"],
                item["values"],
                size=(shape[0], columns)
            )

            restored[name] = (
                matrix.to_dense().reshape(shape)
            )

        else:

            restored[name] = item["tensor"]

    return restored


def compare_storage(model, model_name, sparse_dir):

    sparse_path = (
        sparse_dir / f"{model_name}_csr.pt"
    )

    sparse_state = create_sparse_state_dict(model)

    torch.save(sparse_state, sparse_path)

    loaded_sparse_state = torch.load(
        sparse_path,
        map_location="cpu",
        weights_only=True
    )

    restored_state = restore_sparse_state_dict(
        loaded_sparse_state
    )

    # Verify lossless reconstruction.
    for name, tensor in model.state_dict().items():

        if not torch.equal(
            tensor.cpu(), restored_state[name]
        ):

            raise RuntimeError(
                f"Reconstruction failed: {name}"
            )

    return sparse_path.stat().st_size


def weight_statistics(model):

    total_weights = 0
    nonzero_weights = 0

    for name, parameter in model.named_parameters():

        if name.endswith("weight"):

            total_weights += parameter.numel()

            nonzero_weights += torch.count_nonzero(
                parameter
            ).item()

    return {
        "total_weights": total_weights,
        "nonzero_weights": nonzero_weights,
        "zero_weights": total_weights - nonzero_weights,
        "weight_sparsity": (
            1 - nonzero_weights / total_weights
        )
    }


def collect_models(config):

    checkpoints_dir = Path(
        config["paths"]["checkpoints"]
    )

    models = [{
        "name": "teacher_baseline",
        "method": "baseline",
        "target_ratio": 0.0,
        "path": checkpoints_dir / "teacher_baseline.pt"
    }]

    for method in ["global", "layerwise"]:

        for ratio in config["pruning"]["sparsity_levels"]:

            name = f"{method}_{int(ratio * 100)}"

            models.append({
                "name": name,
                "method": method,
                "target_ratio": ratio,
                "path": checkpoints_dir / f"{name}.pt"
            })

    for ratio in config["pruning"]["structured_levels"]:

        name = f"structured_{int(ratio * 100)}"

        models.append({
            "name": name,
            "method": "structured",
            "target_ratio": ratio,
            "path": checkpoints_dir / f"{name}.pt"
        })

    return models


def save_plots(results, results_dir):

    unstructured = results[
        results["method"].isin(
            ["global", "layerwise"]
        )
    ]

    # Dense versus CSR storage.
    plt.figure(figsize=(10, 6))

    for method in ["global", "layerwise"]:

        subset = unstructured[
            unstructured["method"] == method
        ].sort_values("target_ratio")

        plt.plot(
            subset["target_ratio"] * 100,
            subset["dense_size_mib"],
            marker="o",
            linestyle="--",
            label=f"{method}: Dense"
        )

        plt.plot(
            subset["target_ratio"] * 100,
            subset["sparse_size_mib"],
            marker="s",
            label=f"{method}: CSR"
        )

    plt.xlabel("Target Sparsity (%)")
    plt.ylabel("File Size (MiB)")
    plt.title("Dense vs Sparse CSR Storage")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        results_dir / "task3_storage_comparison.png",
        dpi=200
    )

    plt.close()

    # Unstructured latency.
    plt.figure(figsize=(10, 6))

    for method in ["global", "layerwise"]:

        subset = unstructured[
            unstructured["method"] == method
        ].sort_values("target_ratio")

        plt.plot(
            subset["target_ratio"] * 100,
            subset["median_latency_ms"],
            marker="o",
            label=method.capitalize()
        )

    baseline = results[
        results["method"] == "baseline"
    ].iloc[0]

    plt.axhline(
        baseline["median_latency_ms"],
        linestyle="--",
        label="Teacher Baseline"
    )

    plt.xlabel("Target Sparsity (%)")
    plt.ylabel("Median CPU Latency (ms)")
    plt.title("Unstructured Sparsity vs CPU Latency")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        results_dir / "task3_unstructured_latency.png",
        dpi=200
    )

    plt.close()

    # Structured latency.
    structured = results[
        results["method"].isin(
            ["baseline", "structured"]
        )
    ].sort_values("target_ratio")

    labels = [
        "Baseline" if method == "baseline"
        else f"{ratio:.0%}"
        for method, ratio in zip(
            structured["method"],
            structured["target_ratio"]
        )
    ]

    plt.figure(figsize=(9, 6))

    plt.bar(
        labels,
        structured["median_latency_ms"]
    )

    plt.xlabel("Structured Filter Reduction")
    plt.ylabel("Median CPU Latency (ms)")
    plt.title("Structured Pruning: CPU Inference Latency")
    plt.tight_layout()

    plt.savefig(
        results_dir / "task3_structured_latency.png",
        dpi=200
    )

    plt.close()

    # Speedup across all models.
    plt.figure(figsize=(14, 7))

    plt.bar(
        results["model"],
        results["speedup_vs_baseline"]
    )

    plt.axhline(
        1.0,
        linestyle="--",
        label="Baseline"
    )

    plt.xticks(rotation=60, ha="right")
    plt.ylabel("Speedup (x)")
    plt.title("Measured CPU Speedup Across All Models")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        results_dir / "task3_speedup_comparison.png",
        dpi=200
    )

    plt.close()


def main():

    config = load_config()

    set_seed(config["project"]["seed"])

    results_dir = Path(
        config["paths"]["results"]
    )

    sparse_dir = Path(
        config["paths"]["checkpoints"]
    ) / "sparse"

    results_dir.mkdir(
        parents=True, exist_ok=True
    )

    sparse_dir.mkdir(
        parents=True, exist_ok=True
    )

    specifications = collect_models(config)

    models = {}
    summaries = {}

    print(
        "Starting storage and latency analysis...",
        flush=True
    )

    for spec in specifications:

        name = spec["name"]

        print(
            f"\nPreparing model: {name}",
            flush=True
        )

        if spec["method"] == "structured":

            model = load_structured_model(
                spec["path"], config
            )

        else:

            model = load_teacher_model(
                spec["path"], config
            )

        models[name] = model

        dense_bytes = spec["path"].stat().st_size

        sparse_bytes = compare_storage(
            model, name, sparse_dir
        )

        summaries[name] = {
            "model": name,
            "method": spec["method"],
            "target_ratio": spec["target_ratio"],
            "parameters": count_parameters(model),
            **weight_statistics(model),
            "dense_size_bytes": dense_bytes,
            "sparse_size_bytes": sparse_bytes,
            "dense_size_mib": (
                dense_bytes / (1024 ** 2)
            ),
            "sparse_size_mib": (
                sparse_bytes / (1024 ** 2)
            ),
            "sparse_storage_reduction": (
                1 - sparse_bytes / dense_bytes
            ),
            "reconstruction_verified": True
        }

        print(
            f"Dense size: "
            f"{dense_bytes / (1024 ** 2):.4f} MiB"
        )

        print(
            f"CSR size: "
            f"{sparse_bytes / (1024 ** 2):.4f} MiB"
        )

    # Benchmark every model in three rounds.
    # Randomized order reduces systematic timing bias.

    benchmark_records = []

    names = list(models.keys())

    for round_number in range(1, 4):

        order = names.copy()

        random.Random(
            config["project"]["seed"] + round_number
        ).shuffle(order)

        print(
            f"\nBenchmark round {round_number}/3",
            flush=True
        )

        for name in order:

            set_seed(config["project"]["seed"])

            latency = benchmark_latency(
                models[name], config
            )

            benchmark_records.append({
                "model": name,
                "round": round_number,
                **latency
            })

            print(
                f"{name}: "
                f"{latency['median_latency_ms']:.4f} ms",
                flush=True
            )

    benchmarks = pd.DataFrame(
        benchmark_records
    )

    benchmarks.to_csv(
        results_dir / "task3_benchmark_rounds.csv",
        index=False
    )

    aggregated = benchmarks.groupby(
        "model", as_index=False
    ).agg(
        mean_latency_ms=("mean_latency_ms", "mean"),
        median_latency_ms=("median_latency_ms", "median"),
        p95_latency_ms=("p95_latency_ms", "mean"),
        round_median_std_ms=("median_latency_ms", "std")
    )

    results = pd.DataFrame(
        list(summaries.values())
    ).merge(
        aggregated,
        on="model"
    )

    baseline_latency = results.loc[
        results["model"] == "teacher_baseline",
        "median_latency_ms"
    ].iloc[0]

    results["speedup_vs_baseline"] = (
        baseline_latency
        / results["median_latency_ms"]
    )

    results.to_csv(
        results_dir / "task3_storage_latency_results.csv",
        index=False
    )

    save_plots(results, results_dir)

    print("\nStorage and Latency Results:")

    print(
        results[[
            "model",
            "parameters",
            "dense_size_mib",
            "sparse_size_mib",
            "median_latency_ms",
            "speedup_vs_baseline"
        ]].to_string(index=False)
    )

    print(
        "\nAll sparse checkpoints were "
        "reconstructed successfully."
    )

    print(
        "Storage and latency analysis "
        "completed successfully."
    )


if __name__ == "__main__":
    main()