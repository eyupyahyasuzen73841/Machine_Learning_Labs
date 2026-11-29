
import os
import sys
import json
import random
import time
import subprocess

import numpy as np
import pandas as pd
import torch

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
    load_model,
    load_sample,
    calculate_statistics
)


MAX_THREADS = os.cpu_count() or 1

THREAD_COUNTS = sorted({
    count
    for count in [1, 2, 4, 8, MAX_THREADS]
    if count <= MAX_THREADS
})


def configure_threads(threads):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)


@torch.inference_mode()
def measure_latency(model, sample):
    start = time.perf_counter_ns()

    model(sample)

    end = time.perf_counter_ns()

    return (end - start) / 1_000_000


def run_worker(threads):
    configure_threads(threads)

    model = load_model()
    sample, sample_index, label = load_sample()

    for _ in range(WARMUP):
        model_inference(model, sample)

    measurements = []

    for _ in range(REPETITIONS):
        measurements.append(
            measure_latency(model, sample)
        )

    result = {
        "requested_threads": threads,
        "actual_threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "sample_index": sample_index,
        "measurements": measurements
    }

    print(json.dumps(result))


@torch.inference_mode()
def model_inference(model, sample):
    return model(sample)


def create_plots(summary):
    threads = summary["threads"]

    # Measured versus ideal speedup
    plt.figure(figsize=(9, 6))

    plt.plot(
        threads,
        summary["speedup"],
        marker="o",
        linewidth=2,
        label="Measured speedup",
        color="steelblue"
    )

    plt.plot(
        threads,
        summary["ideal_speedup"],
        linestyle="--",
        marker="s",
        color="gray",
        label="Ideal linear speedup"
    )

    plt.xticks(threads)
    plt.xlabel("CPU threads")
    plt.ylabel("Speedup")
    plt.title("CPU Thread Scaling: Measured versus Ideal")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS / "task4_thread_speedup.png",
        dpi=200
    )

    plt.close()

    # Latency percentiles
    plt.figure(figsize=(9, 6))

    for metric, label in [
        ("p50_ms", "p50"),
        ("p95_ms", "p95"),
        ("p99_ms", "p99")
    ]:
        plt.plot(
            threads,
            summary[metric],
            marker="o",
            label=label
        )

    plt.xticks(threads)
    plt.xlabel("CPU threads")
    plt.ylabel("Latency (ms)")
    plt.title("Latency versus CPU Thread Count")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS / "task4_thread_latency.png",
        dpi=200
    )

    plt.close()

    # Throughput comparison
    plt.figure(figsize=(9, 6))

    plt.errorbar(
        threads,
        summary["throughput_samples_per_second"],
        yerr=summary["throughput_std"],
        marker="o",
        linewidth=2,
        capsize=5,
        color="seagreen"
    )

    plt.xticks(threads)
    plt.xlabel("CPU threads")
    plt.ylabel("Throughput (samples/second)")
    plt.title("CPU Threads versus Throughput")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS / "task4_thread_throughput.png",
        dpi=200
    )

    plt.close()

    # Parallel efficiency
    plt.figure(figsize=(9, 5))

    bars = plt.bar(
        threads.astype(str),
        summary["parallel_efficiency_percent"],
        color="steelblue"
    )

    plt.bar_label(
        bars,
        fmt="%.2f%%",
        padding=4
    )

    plt.axhline(
        100,
        linestyle="--",
        color="gray",
        label="Ideal efficiency"
    )

    plt.xlabel("CPU threads")
    plt.ylabel("Parallel efficiency (%)")
    plt.title("CPU Thread Scaling Efficiency")
    plt.ylim(
        0,
        max(
            100,
            summary["parallel_efficiency_percent"].max()
        ) * 1.2
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        RESULTS / "task4_parallel_efficiency.png",
        dpi=200
    )

    plt.close()


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)

    print("Starting CPU thread scaling benchmark...")
    print(f"Maximum CPU threads: {MAX_THREADS}")
    print(f"Thread counts: {THREAD_COUNTS}")
    print(f"Random seed: {SEED}")
    print(f"Warm-up iterations: {WARMUP}")
    print(f"Repetitions: {REPETITIONS}")
    print(f"Independent rounds: {ROUNDS}")

    raw_records = []
    round_records = []

    rng = random.Random(SEED)

    for round_id in range(1, ROUNDS + 1):
        print(f"\nBenchmark round {round_id}/{ROUNDS}")

        order = THREAD_COUNTS.copy()
        rng.shuffle(order)

        for threads in order:

            env = os.environ.copy()

            env["OMP_NUM_THREADS"] = str(threads)
            env["MKL_NUM_THREADS"] = str(threads)
            env["VECLIB_MAXIMUM_THREADS"] = str(threads)

            process = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "thread_scaling.py"),
                    "--worker",
                    str(threads)
                ],
                capture_output=True,
                text=True,
                env=env
            )

            if process.returncode != 0:
                print(process.stderr)
                raise RuntimeError(
                    f"Worker failed for {threads} threads."
                )

            result = json.loads(
                process.stdout.strip().splitlines()[-1]
            )

            assert result["actual_threads"] == threads
            assert result["interop_threads"] == 1

            values = result["measurements"]

            statistics = calculate_statistics(values)

            statistics.update({
                "round": round_id,
                "threads": threads,
                "actual_threads": result["actual_threads"],
                "sample_index": result["sample_index"]
            })

            round_records.append(statistics)

            for repetition, latency in enumerate(
                values,
                start=1
            ):
                raw_records.append({
                    "round": round_id,
                    "threads": threads,
                    "repetition": repetition,
                    "latency_ms": latency
                })

            print(
                f"Threads: {threads} | "
                f"p50: {statistics['p50_ms']:.6f} ms | "
                f"p95: {statistics['p95_ms']:.6f} ms | "
                f"Throughput: "
                f"{statistics['throughput_samples_per_second']:.2f}"
            )

    raw_df = pd.DataFrame(raw_records)
    rounds_df = pd.DataFrame(round_records)

    expected_count = (
        len(THREAD_COUNTS)
        * REPETITIONS
        * ROUNDS
    )

    assert len(raw_df) == expected_count

    assert (
        raw_df.groupby(
            ["round", "threads"]
        ).size() == REPETITIONS
    ).all()

    assert rounds_df["sample_index"].nunique() == 1

    summary_records = []

    for threads in THREAD_COUNTS:

        group = raw_df[
            raw_df["threads"] == threads
        ]

        values = group["latency_ms"].to_numpy()

        statistics = calculate_statistics(values)

        round_group = rounds_df[
            rounds_df["threads"] == threads
        ]

        statistics.update({
            "threads": threads,
            "throughput_std": float(
                round_group[
                    "throughput_samples_per_second"
                ].std(ddof=1)
            ),
            "round_p50_std_ms": float(
                round_group["p50_ms"].std(ddof=1)
            )
        })

        summary_records.append(statistics)

    summary = pd.DataFrame(summary_records)

    baseline_latency = float(
        summary.loc[
            summary["threads"] == 1,
            "p50_ms"
        ].iloc[0]
    )

    summary["speedup"] = (
        baseline_latency / summary["p50_ms"]
    )

    summary["ideal_speedup"] = summary["threads"]

    summary["parallel_efficiency_percent"] = (
        summary["speedup"]
        / summary["ideal_speedup"]
        * 100
    )

    best_index = summary["p50_ms"].idxmin()

    best_threads = int(
        summary.loc[best_index, "threads"]
    )

    final_summary = {
        "seed": SEED,
        "maximum_cpu_threads": MAX_THREADS,
        "tested_thread_counts": THREAD_COUNTS,
        "warmup_iterations": WARMUP,
        "repetitions_per_round": REPETITIONS,
        "independent_rounds": ROUNDS,
        "total_measurements": len(raw_df),
        "batch_size": 1,
        "best_thread_count": best_threads,
        "best_p50_ms": float(
            summary.loc[best_index, "p50_ms"]
        ),
        "maximum_speedup": float(
            summary.loc[best_index, "speedup"]
        ),
        "precision": "FP32",
        "device": "CPU",
        "interop_threads": 1
    }

    raw_df.to_csv(
        RESULTS / "task4_raw_measurements.csv",
        index=False
    )

    rounds_df.to_csv(
        RESULTS / "task4_benchmark_rounds.csv",
        index=False
    )

    summary.to_csv(
        RESULTS / "task4_thread_scaling_results.csv",
        index=False
    )

    with open(
        RESULTS / "task4_summary.json",
        "w"
    ) as file:
        json.dump(final_summary, file, indent=4)

    create_plots(summary)

    print("\nFinal Thread Scaling Results:")

    print(
        summary[
            [
                "threads",
                "measurements",
                "p50_ms",
                "p95_ms",
                "p99_ms",
                "throughput_samples_per_second",
                "speedup",
                "ideal_speedup",
                "parallel_efficiency_percent"
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\nThread Scaling Summary:")
    print(json.dumps(final_summary, indent=4))

    print(
        "\nCPU thread scaling benchmark "
        "completed successfully."
    )


if __name__ == "__main__":
    if "--worker" in sys.argv:
        run_worker(int(sys.argv[2]))
    else:
        main()
