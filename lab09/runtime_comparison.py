
import json
import random
import time

import numpy as np
import pandas as pd
import torch
import onnx
import onnxruntime as ort

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from latency_benchmark import (
    ROOT,
    RESULTS,
    SEED,
    WARMUP,
    REPETITIONS,
    ROUNDS,
    configure_environment,
    load_model,
    load_sample,
    calculate_statistics
)


ONNX_PATH = ROOT / "exports" / "teacher_baseline.onnx"

THREADS = 1
TOLERANCE = 1e-4

# Two-sided 95% Student t critical value
# for five paired rounds (df = 4).
T_CRITICAL = 2.7764451051977987


def load_onnx_session():

    onnx_model = onnx.load(str(ONNX_PATH))
    onnx.checker.check_model(onnx_model)

    options = ort.SessionOptions()

    options.intra_op_num_threads = THREADS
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

    return session


@torch.inference_mode()
def validate_outputs(
    model,
    session,
    sample,
    input_name
):

    torch_output = model(sample).numpy()

    onnx_output = session.run(
        None,
        {input_name: sample.numpy()}
    )[0]

    differences = np.abs(
        torch_output - onnx_output
    )

    result = {
        "validation_samples": 1,
        "tolerance": TOLERANCE,
        "max_absolute_error": float(
            differences.max()
        ),
        "mean_absolute_error": float(
            differences.mean()
        ),
        "pytorch_prediction": int(
            torch_output.argmax(axis=1)[0]
        ),
        "onnx_prediction": int(
            onnx_output.argmax(axis=1)[0]
        ),
        "numerical_validation_passed": bool(
            np.all(differences <= TOLERANCE)
        ),
        "prediction_agreement": bool(
            np.array_equal(
                torch_output.argmax(axis=1),
                onnx_output.argmax(axis=1)
            )
        )
    }

    assert result["numerical_validation_passed"]
    assert result["prediction_agreement"]

    return result


@torch.inference_mode()
def benchmark(operation):

    for _ in range(WARMUP):
        operation()

    measurements = []

    for _ in range(REPETITIONS):

        start = time.perf_counter_ns()

        operation()

        end = time.perf_counter_ns()

        measurements.append(
            (end - start) / 1_000_000
        )

    return np.asarray(
        measurements,
        dtype=np.float64
    )


def create_plots(raw_df, rounds_df, summary):

    runtimes = ["PyTorch", "ONNX Runtime"]

    # 1. Latency distributions
    plt.figure(figsize=(10, 6))

    for runtime, color in zip(
        runtimes,
        ["steelblue", "seagreen"]
    ):

        values = raw_df.loc[
            raw_df["runtime"] == runtime,
            "latency_ms"
        ]

        plt.hist(
            values,
            bins=35,
            alpha=0.55,
            color=color,
            label=runtime
        )

    plt.xlabel("Latency (ms)")
    plt.ylabel("Frequency")
    plt.title("PyTorch versus ONNX Runtime")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        RESULTS / "task7_latency_distribution.png",
        dpi=200
    )

    plt.close()

    # 2. Latency percentiles
    x = np.arange(3)
    width = 0.35

    plt.figure(figsize=(9, 6))

    for index, runtime in enumerate(runtimes):

        row = summary.loc[
            summary["runtime"] == runtime
        ].iloc[0]

        values = [
            row["p50_ms"],
            row["p95_ms"],
            row["p99_ms"]
        ]

        bars = plt.bar(
            x + (index - 0.5) * width,
            values,
            width,
            label=runtime
        )

        plt.bar_label(
            bars,
            fmt="%.4f",
            padding=3
        )

    plt.xticks(x, ["p50", "p95", "p99"])
    plt.ylabel("Latency (ms)")
    plt.title("Runtime Latency Percentiles")
    plt.legend()
    plt.ylim(
        0,
        summary["p99_ms"].max() * 1.25
    )

    plt.tight_layout()

    plt.savefig(
        RESULTS / "task7_percentile_comparison.png",
        dpi=200
    )

    plt.close()

    # 3. Run-to-run variation
    plt.figure(figsize=(10, 6))

    for runtime in runtimes:

        group = rounds_df[
            rounds_df["runtime"] == runtime
        ].sort_values("round")

        plt.plot(
            group["round"],
            group["p50_ms"],
            marker="o",
            linewidth=2,
            label=runtime
        )

    plt.xticks(range(1, ROUNDS + 1))
    plt.xlabel("Benchmark round")
    plt.ylabel("Median latency (ms)")
    plt.title("Run-to-Run Runtime Variation")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS / "task7_round_variation.png",
        dpi=200
    )

    plt.close()

    # 4. Throughput comparison
    plt.figure(figsize=(8, 5))

    bars = plt.bar(
        summary["runtime"],
        summary["throughput_samples_per_second"],
        yerr=summary["throughput_std"],
        capsize=5,
        color=["steelblue", "seagreen"]
    )

    plt.bar_label(
        bars,
        fmt="%.2f",
        padding=5
    )

    plt.ylabel("Throughput (samples/second)")
    plt.title("Runtime Throughput Comparison")

    upper = (
        summary["throughput_samples_per_second"]
        + summary["throughput_std"]
    ).max()

    plt.ylim(0, upper * 1.25)
    plt.tight_layout()

    plt.savefig(
        RESULTS / "task7_throughput_comparison.png",
        dpi=200
    )

    plt.close()

    # 5. Round-level boxplot
    plt.figure(figsize=(8, 6))

    values = [
        rounds_df.loc[
            rounds_df["runtime"] == runtime,
            "p50_ms"
        ].to_numpy()
        for runtime in runtimes
    ]

    plt.boxplot(
        values,
        tick_labels=runtimes,
        showmeans=True
    )

    plt.ylabel("Round median latency (ms)")
    plt.title("Distribution of Round-Level Medians")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS / "task7_round_boxplot.png",
        dpi=200
    )

    plt.close()


def main():

    RESULTS.mkdir(
        parents=True,
        exist_ok=True
    )

    configure_environment()

    print("Starting runtime comparison...")
    print(f"Random seed: {SEED}")
    print(f"CPU threads: {THREADS}")
    print(f"Warm-up iterations: {WARMUP}")
    print(f"Repetitions: {REPETITIONS}")
    print(f"Independent rounds: {ROUNDS}")

    model = load_model()

    sample, sample_index, label = load_sample()

    session = load_onnx_session()

    input_name = session.get_inputs()[0].name

    numpy_sample = sample.numpy()

    # Prepare inputs outside the timed region.
    onnx_inputs = {
        input_name: numpy_sample
    }

    validation = validate_outputs(
        model,
        session,
        sample,
        input_name
    )

    print("\nNumerical validation:")
    print(json.dumps(validation, indent=4))

    with open(
        RESULTS / "task7_numerical_validation.json",
        "w"
    ) as file:

        json.dump(
            validation,
            file,
            indent=4
        )

    def pytorch_operation():
        return model(sample)

    def onnx_operation():
        return session.run(
            None,
            onnx_inputs
        )

    operations = {
        "PyTorch": pytorch_operation,
        "ONNX Runtime": onnx_operation
    }

    raw_records = []
    round_records = []

    rng = random.Random(SEED)

    for round_id in range(1, ROUNDS + 1):

        print(
            f"\nBenchmark round "
            f"{round_id}/{ROUNDS}"
        )

        order = list(operations.keys())
        rng.shuffle(order)

        for position, runtime in enumerate(
            order,
            start=1
        ):

            values = benchmark(
                operations[runtime]
            )

            statistics = calculate_statistics(
                values
            )

            statistics.update({
                "round": round_id,
                "runtime": runtime,
                "execution_position": position,
                "sample_index": sample_index
            })

            round_records.append(statistics)

            for repetition, latency in enumerate(
                values,
                start=1
            ):

                raw_records.append({
                    "round": round_id,
                    "runtime": runtime,
                    "repetition": repetition,
                    "latency_ms": latency
                })

            print(
                f"{runtime:>12} | "
                f"p50: {statistics['p50_ms']:.6f} ms | "
                f"p95: {statistics['p95_ms']:.6f} ms | "
                f"p99: {statistics['p99_ms']:.6f} ms"
            )

    raw_df = pd.DataFrame(raw_records)

    rounds_df = pd.DataFrame(round_records)

    assert len(raw_df) == (
        2 * ROUNDS * REPETITIONS
    )

    assert (
        raw_df.groupby(
            ["round", "runtime"]
        ).size() == REPETITIONS
    ).all()

    summary_records = []

    for runtime in operations:

        values = raw_df.loc[
            raw_df["runtime"] == runtime,
            "latency_ms"
        ].to_numpy()

        statistics = calculate_statistics(
            values
        )

        round_group = rounds_df[
            rounds_df["runtime"] == runtime
        ]

        statistics.update({
            "runtime": runtime,
            "round_p50_mean_ms": float(
                round_group["p50_ms"].mean()
            ),
            "round_p50_std_ms": float(
                round_group["p50_ms"].std(ddof=1)
            ),
            "throughput_std": float(
                round_group[
                    "throughput_samples_per_second"
                ].std(ddof=1)
            )
        })

        summary_records.append(statistics)

    summary = pd.DataFrame(summary_records)

    pytorch_p50 = float(
        summary.loc[
            summary["runtime"] == "PyTorch",
            "p50_ms"
        ].iloc[0]
    )

    onnx_p50 = float(
        summary.loc[
            summary["runtime"] == "ONNX Runtime",
            "p50_ms"
        ].iloc[0]
    )

    summary["speedup_vs_pytorch"] = (
        pytorch_p50 / summary["p50_ms"]
    )

    # Paired round-level comparison.
    # Positive difference favors ONNX Runtime.
    paired = rounds_df.pivot(
        index="round",
        columns="runtime",
        values="p50_ms"
    ).reset_index()

    paired["difference_ms"] = (
        paired["PyTorch"]
        - paired["ONNX Runtime"]
    )

    differences = (
        paired["difference_ms"].to_numpy()
    )

    mean_difference = float(
        differences.mean()
    )

    difference_std = float(
        differences.std(ddof=1)
    )

    standard_error = (
        difference_std / np.sqrt(ROUNDS)
    )

    assert ROUNDS == 5

    margin = T_CRITICAL * standard_error

    lower = mean_difference - margin
    upper = mean_difference + margin

    exceeds_variation = bool(
        abs(mean_difference) > difference_std
    )

    if lower > 0:

        conclusion = (
            "ONNX Runtime showed lower median latency "
            "in the paired benchmark. The approximate "
            "95% paired confidence interval excludes zero."
        )

    elif upper < 0:

        conclusion = (
            "PyTorch showed lower median latency "
            "in the paired benchmark. The approximate "
            "95% paired confidence interval excludes zero."
        )

    else:

        conclusion = (
            "The runtime difference is inconclusive "
            "relative to run-to-run variation. "
            "The approximate 95% paired confidence "
            "interval includes zero."
        )

    final_summary = {
        "seed": SEED,
        "device": "CPU",
        "precision": "FP32",
        "batch_size": 1,
        "cpu_threads": THREADS,
        "interop_threads": 1,
        "warmup_iterations": WARMUP,
        "repetitions_per_round": REPETITIONS,
        "independent_rounds": ROUNDS,
        "total_measurements": len(raw_df),
        "sample_index": sample_index,
        "pytorch_version": torch.__version__,
        "onnxruntime_version": ort.__version__,
        "onnx_execution_provider":
            session.get_providers(),
        "onnx_graph_optimization": "ORT_ENABLE_ALL",
        "pytorch_p50_ms": pytorch_p50,
        "onnx_p50_ms": onnx_p50,
        "onnx_speedup_vs_pytorch":
            pytorch_p50 / onnx_p50,
        "paired_mean_difference_ms":
            mean_difference,
        "paired_difference_std_ms":
            difference_std,
        "paired_standard_error_ms":
            float(standard_error),
        "paired_95_percent_ci_ms": [
            float(lower),
            float(upper)
        ],
        "difference_exceeds_one_paired_std":
            exceeds_variation,
        "onnx_faster_rounds": int(
            (differences > 0).sum()
        ),
        "pytorch_faster_rounds": int(
            (differences < 0).sum()
        ),
        "conclusion": conclusion,
        "numerical_validation": validation,
        "limitations": [
            "Only five paired benchmark rounds.",
            "Confidence interval assumes approximately normal independent paired differences.",
            "Rounds share the same process and may be affected by temporal dependence.",
            "Individual repetitions are not treated as independent statistical trials.",
            "One fixed normalized Fashion-MNIST sample is used.",
            "Numerical validation is limited to the benchmark sample.",
            "Model loading and preprocessing are excluded.",
            "Runtime API overhead is included.",
            "Results are hardware and software specific."
        ]
    }

    raw_df.to_csv(
        RESULTS / "task7_raw_measurements.csv",
        index=False
    )

    rounds_df.to_csv(
        RESULTS / "task7_benchmark_rounds.csv",
        index=False
    )

    summary.to_csv(
        RESULTS / "task7_runtime_comparison.csv",
        index=False
    )

    paired.to_csv(
        RESULTS / "task7_paired_differences.csv",
        index=False
    )

    with open(
        RESULTS / "task7_summary.json",
        "w"
    ) as file:

        json.dump(
            final_summary,
            file,
            indent=4
        )

    create_plots(
        raw_df,
        rounds_df,
        summary
    )

    print("\nFinal Runtime Comparison:")

    print(
        summary[
            [
                "runtime",
                "measurements",
                "p50_ms",
                "p95_ms",
                "p99_ms",
                "throughput_samples_per_second",
                "round_p50_std_ms",
                "speedup_vs_pytorch"
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\nPaired Round Differences:")

    print(
        paired.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\nRuntime Comparison Summary:")

    print(
        json.dumps(
            final_summary,
            indent=4
        )
    )

    print(
        "\nRuntime comparison completed successfully."
    )


if __name__ == "__main__":
    main()
