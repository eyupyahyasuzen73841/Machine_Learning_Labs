
import json
import random
import time

import numpy as np
import pandas as pd
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from latency_benchmark import (
    RESULTS,
    SEED,
    WARMUP,
    REPETITIONS,
    ROUNDS,
    configure_environment
)


MATRIX_SIZES = [128, 256, 512, 1024, 2048]

VECTOR_SIZE = 16_777_216

PUBLISHED_MEMORY_BANDWIDTH_GBS = 100.0

HARDWARE_SOURCE = (
    "https://www.apple.com/newsroom/2022/06/"
    "apple-unveils-m2-with-breakthrough-"
    "performance-and-capabilities/"
)

CPU_REFERENCE_SOURCE = (
    "https://github.com/ToExperienceMore/"
    "apple-m2-gemm-benchmarks"
)

# Published third-party theoretical estimate for
# one M2 performance core using FP32 NEON.
# This is not an official Apple specification.
NEON_REFERENCE_GFLOPS = 112.0


@torch.inference_mode()
def measure_operation(operation):
    for _ in range(WARMUP):
        operation()

    measurements = []

    for _ in range(REPETITIONS):
        start = time.perf_counter_ns()

        operation()

        end = time.perf_counter_ns()

        measurements.append(
            (end - start) / 1_000_000_000
        )

    return np.asarray(
        measurements,
        dtype=np.float64
    )


def summarize_times(values):
    return {
        "measurements": len(values),
        "mean_seconds": float(values.mean()),
        "median_seconds": float(np.median(values)),
        "std_seconds": float(values.std(ddof=1)),
        "p95_seconds": float(
            np.percentile(values, 95)
        ),
        "p99_seconds": float(
            np.percentile(values, 99)
        )
    }


def create_plots(matrix_df, memory_df,
                 compute_reference, bandwidth_reference):

    # Matrix multiplication performance
    plt.figure(figsize=(9, 6))

    plt.plot(
        matrix_df["matrix_size"],
        matrix_df["achieved_gflops"],
        marker="o",
        linewidth=2,
        color="steelblue",
        label="Measured FP32 performance"
    )

    plt.axhline(
        NEON_REFERENCE_GFLOPS,
        linestyle="--",
        color="orange",
        label="Third-party single-core NEON estimate"
    )

    plt.xscale("log", base=2)
    plt.xticks(MATRIX_SIZES, MATRIX_SIZES)
    plt.xlabel("Matrix dimension N")
    plt.ylabel("Achieved performance (GFLOP/s)")
    plt.title("FP32 Matrix Multiplication Performance")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        RESULTS / "task5_matrix_performance.png",
        dpi=200
    )

    plt.close()

    # Matrix multiplication latency
    plt.figure(figsize=(9, 6))

    plt.plot(
        matrix_df["matrix_size"],
        matrix_df["median_seconds"] * 1000,
        marker="o",
        color="seagreen"
    )

    plt.xscale("log", base=2)
    plt.yscale("log")
    plt.xticks(MATRIX_SIZES, MATRIX_SIZES)
    plt.xlabel("Matrix dimension N")
    plt.ylabel("Median latency (ms)")
    plt.title("Matrix Multiplication Latency")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS / "task5_matrix_latency.png",
        dpi=200
    )

    plt.close()

    # Memory bandwidth comparison
    measured_bandwidth = float(
        memory_df["achieved_bandwidth_gbs"].iloc[0]
    )

    plt.figure(figsize=(9, 5))

    bars = plt.bar(
        ["Measured vector add", "Published SoC peak"],
        [
            measured_bandwidth,
            PUBLISHED_MEMORY_BANDWIDTH_GBS
        ],
        color=["steelblue", "gray"]
    )

    plt.bar_label(
        bars,
        fmt="%.2f",
        padding=4
    )

    plt.ylabel("Bandwidth (GB/s)")
    plt.title("Effective versus Published Memory Bandwidth")
    plt.ylim(
        0,
        max(
            measured_bandwidth,
            PUBLISHED_MEMORY_BANDWIDTH_GBS
        ) * 1.2
    )

    plt.tight_layout()

    plt.savefig(
        RESULTS / "task5_memory_bandwidth.png",
        dpi=200
    )

    plt.close()

    # Empirical roofline
    intensity = np.logspace(-2, 3, 500)

    roofline = np.minimum(
        compute_reference,
        bandwidth_reference * intensity
    )

    theoretical_reference = np.minimum(
        NEON_REFERENCE_GFLOPS,
        PUBLISHED_MEMORY_BANDWIDTH_GBS * intensity
    )

    plt.figure(figsize=(11, 7))

    plt.loglog(
        intensity,
        roofline,
        linewidth=2,
        color="black",
        label="Empirical roofline reference"
    )

    plt.loglog(
        intensity,
        theoretical_reference,
        linestyle="--",
        color="gray",
        label="Illustrative NEON / SoC reference"
    )

    plt.scatter(
        matrix_df["arithmetic_intensity"],
        matrix_df["achieved_gflops"],
        s=75,
        color="steelblue",
        label="Matrix multiplication"
    )

    for _, row in matrix_df.iterrows():
        plt.annotate(
            f"N={int(row['matrix_size'])}",
            (
                row["arithmetic_intensity"],
                row["achieved_gflops"]
            ),
            xytext=(5, 8),
            textcoords="offset points"
        )

    plt.scatter(
        memory_df["arithmetic_intensity"],
        memory_df["achieved_gflops"],
        color="indianred",
        marker="s",
        s=100,
        label="Element-wise addition"
    )

    ridge_point = (
        compute_reference / bandwidth_reference
    )

    plt.axvline(
        ridge_point,
        linestyle=":",
        color="purple",
        label=f"Empirical ridge: {ridge_point:.2f}"
    )

    plt.xlabel("Arithmetic intensity (FLOP/byte)")
    plt.ylabel("Achieved performance (GFLOP/s)")
    plt.title("Apple M2 CPU Roofline-Style Analysis")
    plt.grid(True, which="both", alpha=0.25)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        RESULTS / "task5_roofline.png",
        dpi=200
    )

    plt.close()


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)

    configure_environment()

    print("Starting roofline-style analysis...")
    print("Processor: Apple M2")
    print(f"CPU threads: {torch.get_num_threads()}")
    print("Precision: FP32")
    print(f"Matrix sizes: {MATRIX_SIZES}")
    print(f"Vector elements: {VECTOR_SIZE}")
    print(f"Warm-up iterations: {WARMUP}")
    print(f"Repetitions: {REPETITIONS}")
    print(f"Independent rounds: {ROUNDS}")

    generator = torch.Generator()
    generator.manual_seed(SEED)

    matrix_inputs = {}

    # Preallocate all inputs and outputs.
    # Allocation is excluded from timing.
    for n in MATRIX_SIZES:

        a = torch.randn(
            (n, n),
            generator=generator,
            dtype=torch.float32
        )

        b = torch.randn(
            (n, n),
            generator=generator,
            dtype=torch.float32
        )

        c = torch.empty(
            (n, n),
            dtype=torch.float32
        )

        matrix_inputs[n] = (a, b, c)

    vector_a = torch.rand(
        VECTOR_SIZE,
        generator=generator,
        dtype=torch.float32
    )

    vector_b = torch.rand(
        VECTOR_SIZE,
        generator=generator,
        dtype=torch.float32
    )

    vector_c = torch.empty_like(vector_a)

    raw_records = []
    round_records = []

    rng = random.Random(SEED)

    for round_id in range(1, ROUNDS + 1):

        print(f"\nBenchmark round {round_id}/{ROUNDS}")

        workloads = MATRIX_SIZES + ["vector_add"]

        rng.shuffle(workloads)

        for workload in workloads:

            if workload == "vector_add":

                def operation():
                    torch.add(
                        vector_a,
                        vector_b,
                        out=vector_c
                    )

                values = measure_operation(operation)

                flop_count = VECTOR_SIZE

                bytes_accessed = 3 * 4 * VECTOR_SIZE

                workload_name = "vector_add"
                matrix_size = 0

            else:

                n = int(workload)

                a, b, c = matrix_inputs[n]

                def operation():
                    torch.mm(a, b, out=c)

                values = measure_operation(operation)

                flop_count = 2 * n ** 3

                # Minimum algorithmic data movement:
                # two FP32 inputs and one FP32 output.
                bytes_accessed = 3 * 4 * n ** 2

                workload_name = f"matmul_{n}"
                matrix_size = n

            statistics = summarize_times(values)

            seconds = statistics["median_seconds"]

            gflops = flop_count / seconds / 1e9

            bandwidth = bytes_accessed / seconds / 1e9

            statistics.update({
                "round": round_id,
                "workload": workload_name,
                "matrix_size": matrix_size,
                "flop_count": flop_count,
                "algorithmic_bytes": bytes_accessed,
                "arithmetic_intensity":
                    flop_count / bytes_accessed,
                "achieved_gflops": gflops,
                "effective_bandwidth_gbs": bandwidth
            })

            round_records.append(statistics)

            for repetition, seconds in enumerate(
                values, start=1
            ):
                raw_records.append({
                    "round": round_id,
                    "workload": workload_name,
                    "matrix_size": matrix_size,
                    "repetition": repetition,
                    "seconds": seconds
                })

            print(
                f"{workload_name:>12} | "
                f"Median: "
                f"{statistics['median_seconds'] * 1000:.6f} ms | "
                f"GFLOP/s: {gflops:.3f} | "
                f"Effective GB/s: {bandwidth:.3f}"
            )

    raw_df = pd.DataFrame(raw_records)
    rounds_df = pd.DataFrame(round_records)

    expected_count = (
        (len(MATRIX_SIZES) + 1)
        * REPETITIONS
        * ROUNDS
    )

    assert len(raw_df) == expected_count

    assert (
        raw_df.groupby(
            ["round", "workload"]
        ).size() == REPETITIONS
    ).all()

    matrix_records = []

    for n in MATRIX_SIZES:

        group = raw_df[
            raw_df["workload"] == f"matmul_{n}"
        ]

        values = group["seconds"].to_numpy()

        statistics = summarize_times(values)

        flop_count = 2 * n ** 3

        algorithmic_bytes = 3 * 4 * n ** 2

        gflops = (
            flop_count
            / statistics["median_seconds"]
            / 1e9
        )

        statistics.update({
            "workload": f"matmul_{n}",
            "matrix_size": n,
            "flop_count": flop_count,
            "algorithmic_bytes": algorithmic_bytes,
            "arithmetic_intensity":
                flop_count / algorithmic_bytes,
            "achieved_gflops": gflops,
            "round_gflops_std": float(
                rounds_df.loc[
                    rounds_df["workload"] == f"matmul_{n}",
                    "achieved_gflops"
                ].std(ddof=1)
            )
        })

        matrix_records.append(statistics)

    matrix_df = pd.DataFrame(matrix_records)

    vector_values = raw_df.loc[
        raw_df["workload"] == "vector_add",
        "seconds"
    ].to_numpy()

    memory_statistics = summarize_times(
        vector_values
    )

    vector_flops = VECTOR_SIZE

    vector_bytes = 3 * 4 * VECTOR_SIZE

    bandwidth = (
        vector_bytes
        / memory_statistics["median_seconds"]
        / 1e9
    )

    memory_statistics.update({
        "workload": "vector_add",
        "vector_elements": VECTOR_SIZE,
        "flop_count": vector_flops,
        "algorithmic_bytes": vector_bytes,
        "arithmetic_intensity":
            vector_flops / vector_bytes,
        "achieved_gflops": (
            vector_flops
            / memory_statistics["median_seconds"]
            / 1e9
        ),
        "achieved_bandwidth_gbs": bandwidth,
        "published_bandwidth_gbs":
            PUBLISHED_MEMORY_BANDWIDTH_GBS,
        "published_bandwidth_percent": (
            bandwidth
            / PUBLISHED_MEMORY_BANDWIDTH_GBS
            * 100
        ),
        "round_bandwidth_std": float(
            rounds_df.loc[
                rounds_df["workload"] == "vector_add",
                "effective_bandwidth_gbs"
            ].std(ddof=1)
        )
    })

    memory_df = pd.DataFrame([
        memory_statistics
    ])

    # Empirical, workload-specific references.
    # These are not independently measured hardware peaks.
    compute_reference = float(
        matrix_df["achieved_gflops"].max()
    )

    bandwidth_reference = bandwidth

    ridge_point = (
        compute_reference / bandwidth_reference
    )

    classification_records = []

    combined = pd.concat(
        [matrix_df, memory_df],
        ignore_index=True
    )

    for _, row in combined.iterrows():

        intensity = float(
            row["arithmetic_intensity"]
        )

        achieved = float(
            row["achieved_gflops"]
        )

        memory_ceiling = (
            bandwidth_reference * intensity
        )

        empirical_ceiling = min(
            compute_reference,
            memory_ceiling
        )

        if intensity < ridge_point:
            classification = "Potentially memory-bound"
        else:
            classification = "Potentially compute-bound"

        classification_records.append({
            "workload": row["workload"],
            "arithmetic_intensity": intensity,
            "achieved_gflops": achieved,
            "empirical_compute_reference_gflops":
                compute_reference,
            "memory_ceiling_gflops":
                memory_ceiling,
            "empirical_roofline_gflops":
                empirical_ceiling,
            "empirical_roofline_percent": (
                achieved / empirical_ceiling * 100
            ),
            "classification": classification,
            "classification_basis":
                "Empirical roofline; not hardware-counter proof"
        })

    classification_df = pd.DataFrame(
        classification_records
    )

    summary = {
        "processor": "Apple M2",
        "cpu_threads": torch.get_num_threads(),
        "precision": "FP32",
        "seed": SEED,
        "warmup_iterations": WARMUP,
        "repetitions_per_round": REPETITIONS,
        "independent_rounds": ROUNDS,
        "total_measurements": len(raw_df),
        "matrix_sizes": MATRIX_SIZES,
        "vector_elements": VECTOR_SIZE,
        "published_soc_bandwidth_gbs":
            PUBLISHED_MEMORY_BANDWIDTH_GBS,
        "published_hardware_source":
            HARDWARE_SOURCE,
        "official_cpu_fp32_peak_available": False,
        "third_party_neon_estimate_gflops":
            NEON_REFERENCE_GFLOPS,
        "third_party_reference_source":
            CPU_REFERENCE_SOURCE,
        "empirical_compute_reference_gflops":
            compute_reference,
        "empirical_bandwidth_reference_gbs":
            bandwidth_reference,
        "empirical_ridge_point_flops_per_byte":
            ridge_point,
        "vector_working_set_mib":
            vector_bytes / (1024 ** 2),
        "limitations": [
            "Published SoC bandwidth is shared.",
            "Single-core NEON estimate is not an official CPU peak.",
            "PyTorch matrix kernels may use other CPU-side acceleration.",
            "Actual matrix memory traffic may exceed minimum algorithmic bytes.",
            "Effective bandwidth is not a hardware-counter measurement.",
            "Empirical reference is derived from tested workloads.",
            "Roofline classifications indicate potential bottlenecks."
        ]
    }

    raw_df.to_csv(
        RESULTS / "task5_raw_measurements.csv",
        index=False
    )

    rounds_df.to_csv(
        RESULTS / "task5_benchmark_rounds.csv",
        index=False
    )

    matrix_df.to_csv(
        RESULTS / "task5_matrix_results.csv",
        index=False
    )

    memory_df.to_csv(
        RESULTS / "task5_memory_results.csv",
        index=False
    )

    classification_df.to_csv(
        RESULTS / "task5_roofline_classification.csv",
        index=False
    )

    with open(
        RESULTS / "task5_summary.json",
        "w"
    ) as file:
        json.dump(summary, file, indent=4)

    create_plots(
        matrix_df,
        memory_df,
        compute_reference,
        bandwidth_reference
    )

    print("\nMatrix Multiplication Results:")

    print(
        matrix_df[
            [
                "matrix_size",
                "median_seconds",
                "arithmetic_intensity",
                "achieved_gflops",
                "round_gflops_std"
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\nMemory Bandwidth Results:")

    print(
        memory_df[
            [
                "vector_elements",
                "median_seconds",
                "achieved_bandwidth_gbs",
                "published_bandwidth_percent"
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\nRoofline Classification:")

    print(
        classification_df[
            [
                "workload",
                "arithmetic_intensity",
                "achieved_gflops",
                "classification"
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\nRoofline Summary:")
    print(json.dumps(summary, indent=4))

    print(
        "\nRoofline analysis completed successfully."
    )


if __name__ == "__main__":
    main()
