
import copy
import random
import json

import torch
import torch.nn as nn
import pandas as pd
import matplotlib.pyplot as plt

from torch.ao.quantization import (
    fuse_modules,
    convert
)

from model import TeacherCNN, StudentCNN

from dynamic_quantization import (
    BACKEND,
    CHECKPOINTS,
    RESULTS,
    BENCHMARK_ROUNDS,
    set_seed,
    load_baseline,
    get_test_loader,
    evaluate,
    benchmark_latency,
    save_model,
    create_dynamic_model
)

from static_quantization import (
    QuantizableTeacher,
    get_calibration_loader,
    calibrate
)

from torch.ao.quantization import (
    get_default_qconfig,
    prepare
)


class QuantizableCNN(QuantizableTeacher):

    def fuse_model(self):

        for sequence in [
            self.features,
            self.classifier
        ]:

            layers = list(sequence.children())
            groups = []

            for i in range(len(layers) - 1):

                if (
                    isinstance(
                        layers[i],
                        (nn.Conv2d, nn.Linear)
                    )
                    and isinstance(
                        layers[i + 1],
                        nn.ReLU
                    )
                ):
                    groups.append([
                        str(i),
                        str(i + 1)
                    ])

            if groups:
                fuse_modules(
                    sequence,
                    groups,
                    inplace=True
                )


def load_pruned_model():

    checkpoint = torch.load(
        CHECKPOINTS / "structured_50.pt",
        map_location="cpu",
        weights_only=True
    )

    state_dict = checkpoint["state_dict"]

    model = TeacherCNN()

    # Reconstruct the physically pruned architecture
    # from the saved tensor dimensions.
    for name, module in list(
        model.named_modules()
    ):

        if not isinstance(
            module,
            (nn.Conv2d, nn.Linear)
        ):
            continue

        weight = state_dict[
            name + ".weight"
        ]

        has_bias = (
            name + ".bias" in state_dict
        )

        if isinstance(module, nn.Conv2d):

            replacement = nn.Conv2d(
                in_channels=weight.shape[1],
                out_channels=weight.shape[0],
                kernel_size=module.kernel_size,
                stride=module.stride,
                padding=module.padding,
                dilation=module.dilation,
                bias=has_bias
            )

        else:

            replacement = nn.Linear(
                in_features=weight.shape[1],
                out_features=weight.shape[0],
                bias=has_bias
            )

        parent_name, child_name = (
            name.rsplit(".", 1)
        )

        parent = model.get_submodule(
            parent_name
        )

        setattr(
            parent,
            child_name,
            replacement
        )

    model.load_state_dict(state_dict)

    return model.cpu().eval()


def load_distilled_model():

    model = StudentCNN()

    model.load_state_dict(
        torch.load(
            CHECKPOINTS / "student_distilled.pt",
            map_location="cpu",
            weights_only=True
        )
    )

    return model.cpu().eval()


def create_static_model(model, calibration_loader):

    quantizable = QuantizableCNN(model)

    quantizable.cpu().eval()

    quantizable.fuse_model()

    quantizable.qconfig = get_default_qconfig(
        BACKEND
    )

    prepare(
        quantizable,
        inplace=True
    )

    calibrate(
        quantizable,
        calibration_loader
    )

    quantized = convert(
        quantizable,
        inplace=False
    )

    quantized.eval()

    quantized_convolutions = [
        name
        for name, module
        in quantized.named_modules()
        if isinstance(
            module,
            torch.ao.nn.quantized.Conv2d
        )
    ]

    if not quantized_convolutions:
        raise RuntimeError(
            "Static convolution quantization failed."
        )

    print(
        "Quantized convolution layers:",
        quantized_convolutions
    )

    return quantized


def verify_reload(model, path, sample):

    restored = copy.deepcopy(model)

    restored.load_state_dict(
        torch.load(
            path,
            map_location="cpu",
            weights_only=True
        )
    )

    restored.eval()

    with torch.inference_mode():

        torch.testing.assert_close(
            model(sample),
            restored(sample),
            rtol=0,
            atol=0
        )


def count_parameters(model):

    return sum(
        p.numel()
        for p in model.parameters()
    )


def main():

    set_seed()

    torch.set_num_threads(1)

    if BACKEND not in (
        torch.backends.quantized.supported_engines
    ):
        raise RuntimeError(
            "Required quantization backend unavailable."
        )

    torch.backends.quantized.engine = BACKEND

    print("Starting combined optimization study...")
    print(f"Quantization backend: {BACKEND}")

    test_loader = get_test_loader()

    calibration_loader = (
        get_calibration_loader()
    )

    sample = next(
        iter(test_loader)
    )[0][:1]

    print("\nLoading Lab 7 models...")

    baseline = load_baseline()
    pruned = load_pruned_model()
    distilled = load_distilled_model()

    parameter_counts = {
        "baseline": count_parameters(baseline),
        "pruned": count_parameters(pruned),
        "distilled": count_parameters(distilled)
    }

    print(parameter_counts)

    print("\nCreating dynamic INT8 baseline...")

    dynamic = create_dynamic_model(
        baseline
    )

    dynamic.load_state_dict(
        torch.load(
            CHECKPOINTS / "dynamic_int8.pt",
            map_location="cpu",
            weights_only=True
        )
    )

    print("\nPreparing static INT8 baseline...")

    static = create_static_model(
        baseline,
        calibration_loader
    )

    static.load_state_dict(
        torch.load(
            CHECKPOINTS / "static_int8.pt",
            map_location="cpu",
            weights_only=True
        )
    )

    print("\nCreating pruned + static INT8...")

    pruned_quantized = create_static_model(
        pruned,
        calibration_loader
    )

    print("\nCreating distilled + static INT8...")

    distilled_quantized = create_static_model(
        distilled,
        calibration_loader
    )

    models = {
        "baseline": baseline,
        "pruned": pruned,
        "distilled": distilled,
        "dynamic_quant": dynamic,
        "static_quant": static,
        "pruned_quant": pruned_quantized,
        "distilled_quant": distilled_quantized
    }

    parent_models = {
        "baseline": "baseline",
        "pruned": "pruned",
        "distilled": "distilled",
        "dynamic_quant": "baseline",
        "static_quant": "baseline",
        "pruned_quant": "pruned",
        "distilled_quant": "distilled"
    }

    precisions = {
        "baseline": "FP32",
        "pruned": "FP32",
        "distilled": "FP32",
        "dynamic_quant": "Mixed FP32/INT8",
        "static_quant": "Static INT8",
        "pruned_quant": "Static INT8",
        "distilled_quant": "Static INT8"
    }

    sizes = {}
    evaluations = {}

    for name, model in models.items():

        print(f"\nEvaluating {name}...")

        filename = f"task5_{name}.pt"

        sizes[name] = save_model(
            model,
            filename
        )

        verify_reload(
            model,
            CHECKPOINTS / filename,
            sample
        )

        evaluations[name] = evaluate(
            model,
            test_loader
        )

        print(
            "Accuracy:",
            f"{evaluations[name]['accuracy']:.4f}"
        )

        print(
            "Size:",
            f"{sizes[name]['size_mib']:.4f} MiB"
        )

        print("Checkpoint validation passed.")

    benchmark_records = []

    for round_number in range(
        1, BENCHMARK_ROUNDS + 1
    ):

        print(
            f"\nBenchmark round "
            f"{round_number}/{BENCHMARK_ROUNDS}"
        )

        names = list(models.keys())

        random.shuffle(names)

        for name in names:

            timing = benchmark_latency(
                models[name],
                sample
            )

            benchmark_records.append({
                "round": round_number,
                "model": name,
                **timing
            })

            print(
                f"{name}: "
                f"{timing['median_latency_ms']:.4f} ms"
            )

    benchmark_df = pd.DataFrame(
        benchmark_records
    )

    benchmark_df.to_csv(
        RESULTS / "task5_benchmark_rounds.csv",
        index=False
    )

    records = []

    for name in models:

        subset = benchmark_df[
            benchmark_df["model"] == name
        ]

        records.append({
            "model": name,
            "precision": precisions[name],
            "backend": BACKEND,
            "architecture_parameters": (
                parameter_counts[
                    parent_models[name]
                ]
            ),
            **evaluations[name],
            **sizes[name],
            "mean_latency_ms": subset[
                "mean_latency_ms"
            ].mean(),
            "median_latency_ms": subset[
                "median_latency_ms"
            ].median(),
            "p95_latency_ms": subset[
                "p95_latency_ms"
            ].mean()
        })

    df = pd.DataFrame(records)

    baseline_row = df.iloc[0]

    df["accuracy_change_pp"] = (
        df["accuracy"] -
        baseline_row["accuracy"]
    ) * 100

    df["compression_ratio"] = (
        baseline_row["size_bytes"] /
        df["size_bytes"]
    )

    df["size_reduction_percent"] = (
        1 -
        df["size_bytes"] /
        baseline_row["size_bytes"]
    ) * 100

    df["speedup"] = (
        baseline_row["median_latency_ms"] /
        df["median_latency_ms"]
    )

    df.to_csv(
        RESULTS / "task5_model_comparison.csv",
        index=False
    )

    final_columns = [
        "model",
        "precision",
        "architecture_parameters",
        "accuracy",
        "size_mib",
        "median_latency_ms",
        "compression_ratio",
        "speedup",
        "accuracy_change_pp"
    ]

    df[final_columns].to_csv(
        RESULTS / "task5_final_comparison.csv",
        index=False
    )

    # Accuracy versus latency and model size.
    scatter_charts = [
        (
            "median_latency_ms",
            "Median Latency (ms)",
            "Accuracy vs Inference Latency",
            "task5_accuracy_vs_latency.png"
        ),
        (
            "size_mib",
            "Model Size (MiB)",
            "Accuracy vs Model Size",
            "task5_accuracy_vs_size.png"
        )
    ]

    for column, xlabel, title, filename in scatter_charts:

        plt.figure(figsize=(11, 7))

        for _, row in df.iterrows():

            plt.scatter(
                row[column],
                row["accuracy"] * 100,
                s=90,
                label=row["model"]
            )

        plt.xlabel(xlabel)
        plt.ylabel("Test Accuracy (%)")
        plt.title(title)
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            RESULTS / filename,
            dpi=200
        )

        plt.close()

    bar_charts = [
        (
            df["accuracy"] * 100,
            "Accuracy (%)",
            "task5_accuracy_comparison.png"
        ),
        (
            df["size_mib"],
            "Model Size (MiB)",
            "task5_size_comparison.png"
        ),
        (
            df["median_latency_ms"],
            "Median Latency (ms)",
            "task5_latency_comparison.png"
        ),
        (
            df["speedup"],
            "Speedup vs FP32",
            "task5_speedup_comparison.png"
        )
    ]

    for values, ylabel, filename in bar_charts:

        plt.figure(figsize=(11, 6))

        bars = plt.bar(
            df["model"],
            values
        )

        plt.bar_label(
            bars,
            fmt="%.3f",
            padding=3
        )

        plt.ylabel(ylabel)
        plt.xticks(rotation=30, ha="right")
        plt.ylim(0, max(values) * 1.15)
        plt.tight_layout()

        plt.savefig(
            RESULTS / filename,
            dpi=200
        )

        plt.close()

    best_accuracy = df.loc[
        df["accuracy"].idxmax()
    ]

    fastest = df.loc[
        df["median_latency_ms"].idxmin()
    ]

    smallest = df.loc[
        df["size_bytes"].idxmin()
    ]

    summary = {
        "models_compared": len(df),
        "backend": BACKEND,
        "highest_accuracy_model": best_accuracy["model"],
        "highest_accuracy": float(best_accuracy["accuracy"]),
        "fastest_model": fastest["model"],
        "fastest_latency_ms": float(
            fastest["median_latency_ms"]
        ),
        "smallest_model": smallest["model"],
        "smallest_size_mib": float(
            smallest["size_mib"]
        )
    }

    with open(
        RESULTS / "task5_summary.json",
        "w"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\nFinal Model Comparison:")

    print(
        df[final_columns].to_string(
            index=False
        )
    )

    print("\nOptimization Summary:")

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print(
        "\nCombined optimization study "
        "completed successfully."
    )


if __name__ == "__main__":
    main()
