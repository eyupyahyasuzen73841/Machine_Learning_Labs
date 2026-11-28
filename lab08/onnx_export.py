
import time
import json

from pathlib import Path

import torch
import onnx
import onnxruntime as ort
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from dynamic_quantization import (
    SEED,
    RESULTS,
    WARMUP_RUNS,
    BENCHMARK_RUNS,
    BENCHMARK_ROUNDS,
    set_seed,
    load_baseline,
    get_test_loader,
    benchmark_latency
)


EXPORTS = Path("exports")
EXPORTS.mkdir(parents=True, exist_ok=True)

ONNX_PATH = EXPORTS / "teacher_baseline.onnx"

TOLERANCE = 1e-4
OPSET_VERSION = 17


def export_model(model, sample):

    print("\nExporting PyTorch model to ONNX...")

    torch.onnx.export(
        model,
        sample,
        str(ONNX_PATH),
        export_params=True,
        opset_version=OPSET_VERSION,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "output": {0: "batch_size"}
        },
        dynamo=False
    )

    print(f"Exported model: {ONNX_PATH}")

    print("\nChecking ONNX model...")

    onnx_model = onnx.load(str(ONNX_PATH))

    onnx.checker.check_model(onnx_model)

    print("ONNX model validation passed.")


def create_session():

    options = ort.SessionOptions()

    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1

    options.execution_mode = (
        ort.ExecutionMode.ORT_SEQUENTIAL
    )

    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    session = ort.InferenceSession(
        str(ONNX_PATH),
        sess_options=options,
        providers=["CPUExecutionProvider"]
    )

    print("\nONNX Runtime providers:")
    print(session.get_providers())

    return session


@torch.inference_mode()
def validate_outputs(model, session, loader):

    total = 0
    pytorch_correct = 0
    onnx_correct = 0
    matching_predictions = 0

    max_absolute_error = 0.0
    absolute_error_sum = 0.0
    squared_error_sum = 0.0

    total_outputs = 0
    outputs_outside_tolerance = 0

    batch_records = []

    for batch_index, (images, labels) in enumerate(
        loader
    ):

        pytorch_outputs = model(images).numpy()

        onnx_outputs = session.run(
            ["output"],
            {"input": images.numpy()}
        )[0]

        if not np.isfinite(onnx_outputs).all():
            raise RuntimeError(
                "Non-finite ONNX output detected."
            )

        difference = (
            pytorch_outputs.astype(np.float64)
            - onnx_outputs.astype(np.float64)
        )

        absolute_error = np.abs(difference)

        batch_max_error = float(
            absolute_error.max()
        )

        max_absolute_error = max(
            max_absolute_error,
            batch_max_error
        )

        absolute_error_sum += float(
            absolute_error.sum()
        )

        squared_error_sum += float(
            np.square(difference).sum()
        )

        total_outputs += difference.size

        outputs_outside_tolerance += int(
            np.count_nonzero(
                absolute_error > TOLERANCE
            )
        )

        pytorch_predictions = np.argmax(
            pytorch_outputs,
            axis=1
        )

        onnx_predictions = np.argmax(
            onnx_outputs,
            axis=1
        )

        targets = labels.numpy()

        pytorch_correct += int(
            np.sum(
                pytorch_predictions == targets
            )
        )

        onnx_correct += int(
            np.sum(
                onnx_predictions == targets
            )
        )

        matching_predictions += int(
            np.sum(
                pytorch_predictions == onnx_predictions
            )
        )

        total += labels.size(0)

        batch_records.append({
            "batch": batch_index,
            "samples": labels.size(0),
            "max_absolute_error": batch_max_error,
            "mean_absolute_error": float(
                absolute_error.mean()
            ),
            "mse": float(
                np.square(difference).mean()
            )
        })

    pd.DataFrame(batch_records).to_csv(
        RESULTS / "task4_validation_batches.csv",
        index=False
    )

    return {
        "test_samples": total,
        "compared_output_values": total_outputs,
        "tolerance": TOLERANCE,
        "max_absolute_error": max_absolute_error,
        "mean_absolute_error": (
            absolute_error_sum / total_outputs
        ),
        "mse": (
            squared_error_sum / total_outputs
        ),
        "outputs_outside_tolerance": (
            outputs_outside_tolerance
        ),
        "pytorch_accuracy": (
            pytorch_correct / total
        ),
        "onnx_accuracy": (
            onnx_correct / total
        ),
        "prediction_agreement": (
            matching_predictions / total
        ),
        "validation_passed": (
            max_absolute_error <= TOLERANCE
        )
    }


def benchmark_onnx(session, sample):

    inputs = {
        "input": sample.numpy()
    }

    for _ in range(WARMUP_RUNS):
        session.run(["output"], inputs)

    timings = []

    for _ in range(BENCHMARK_RUNS):

        start = time.perf_counter()

        session.run(["output"], inputs)

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        timings.append(elapsed)

    return {
        "mean_latency_ms": float(
            np.mean(timings)
        ),
        "median_latency_ms": float(
            np.median(timings)
        ),
        "p95_latency_ms": float(
            np.percentile(timings, 95)
        )
    }


def main():

    set_seed()

    torch.set_num_threads(1)

    print("Starting ONNX export study...")

    print(f"PyTorch: {torch.__version__}")
    print(f"ONNX: {onnx.__version__}")
    print(f"ONNX Runtime: {ort.__version__}")

    model = load_baseline()

    loader = get_test_loader()

    sample = next(iter(loader))[0][:1]

    export_model(model, sample)

    session = create_session()

    print("\nValidating numerical agreement...")

    validation = validate_outputs(
        model,
        session,
        loader
    )

    with open(
        RESULTS / "task4_onnx_validation.json",
        "w"
    ) as file:

        json.dump(
            validation,
            file,
            indent=4
        )

    print(
        json.dumps(
            validation,
            indent=4
        )
    )

    if not validation["validation_passed"]:
        raise RuntimeError(
            "ONNX numerical validation failed."
        )

    print("\nNumerical validation passed.")

    benchmark_records = []

    for round_number in range(
        1, BENCHMARK_ROUNDS + 1
    ):

        print(
            f"\nBenchmark round "
            f"{round_number}/{BENCHMARK_ROUNDS}"
        )

        if round_number % 2 == 1:
            order = ["pytorch", "onnx_runtime"]
        else:
            order = ["onnx_runtime", "pytorch"]

        for name in order:

            if name == "pytorch":
                timing = benchmark_latency(
                    model,
                    sample
                )
            else:
                timing = benchmark_onnx(
                    session,
                    sample
                )

            benchmark_records.append({
                "round": round_number,
                "runtime": name,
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
        RESULTS / "task4_benchmark_rounds.csv",
        index=False
    )

    pytorch_size = Path(
        "checkpoints/teacher_baseline.pt"
    ).stat().st_size

    onnx_size = ONNX_PATH.stat().st_size

    records = []

    for name in ["pytorch", "onnx_runtime"]:

        subset = benchmark_df[
            benchmark_df["runtime"] == name
        ]

        size = (
            pytorch_size
            if name == "pytorch"
            else onnx_size
        )

        records.append({
            "runtime": name,
            "precision": "FP32",
            "accuracy": (
                validation["pytorch_accuracy"]
                if name == "pytorch"
                else validation["onnx_accuracy"]
            ),
            "size_bytes": size,
            "size_mib": size / (1024 ** 2),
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

    df["speedup"] = (
        df.iloc[0]["median_latency_ms"] /
        df["median_latency_ms"]
    )

    df.to_csv(
        RESULTS / "task4_onnx_comparison.csv",
        index=False
    )

    labels = [
        "PyTorch FP32",
        "ONNX Runtime FP32"
    ]

    charts = [
        (
            df["median_latency_ms"],
            "Median Latency (ms)",
            "PyTorch vs ONNX Runtime Latency",
            "task4_latency_comparison.png"
        ),
        (
            df["size_mib"],
            "Model Size (MiB)",
            "PyTorch vs ONNX Model Size",
            "task4_size_comparison.png"
        ),
        (
            df["accuracy"] * 100,
            "Test Accuracy (%)",
            "PyTorch vs ONNX Accuracy",
            "task4_accuracy_comparison.png"
        )
    ]

    for values, ylabel, title, filename in charts:

        plt.figure(figsize=(8, 5))

        bars = plt.bar(
            labels,
            values,
            color=["steelblue", "seagreen"]
        )

        plt.bar_label(
            bars,
            fmt="%.4f",
            padding=3
        )

        plt.ylabel(ylabel)
        plt.title(title)
        plt.ylim(0, max(values) * 1.15)
        plt.tight_layout()

        plt.savefig(
            RESULTS / filename,
            dpi=200
        )

        plt.close()

    batches = pd.read_csv(
        RESULTS / "task4_validation_batches.csv"
    )

    plt.figure(figsize=(10, 5))

    plt.plot(
        batches["batch"],
        batches["max_absolute_error"],
        label="Maximum absolute error"
    )

    plt.axhline(
        TOLERANCE,
        color="red",
        linestyle="--",
        label="Required tolerance"
    )

    plt.xlabel("Test Batch")
    plt.ylabel("Absolute Error")
    plt.title("ONNX Numerical Validation")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS / "task4_numerical_validation.png",
        dpi=200
    )

    plt.close()

    print("\nFinal ONNX Comparison:")

    print(df.to_string(index=False))

    print(
        "\nONNX export study "
        "completed successfully."
    )


if __name__ == "__main__":
    main()
