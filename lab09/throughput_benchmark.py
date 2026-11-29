
import json
import random
import time

import numpy as np
import pandas as pd
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from torchvision import datasets, transforms

from latency_benchmark import (
    ROOT,
    RESULTS,
    SEED,
    WARMUP,
    REPETITIONS,
    ROUNDS,
    configure_environment,
    load_model
)


BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128]


def prepare_batches():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    dataset = datasets.FashionMNIST(
        root=str(ROOT / "data"),
        train=False,
        download=True,
        transform=transform
    )

    rng = np.random.default_rng(SEED)

    indices = rng.choice(
        len(dataset),
        size=max(BATCH_SIZES),
        replace=False
    )

    images = torch.stack([
        dataset[int(index)][0]
        for index in indices
    ]).contiguous()

    batches = {
        size: images[:size].contiguous()
        for size in BATCH_SIZES
    }

    pd.DataFrame({
        "sample_index": indices
    }).to_csv(
        RESULTS / "task3_sample_indices.csv",
        index=False
    )

    return batches


@torch.inference_mode()
def benchmark_batch(model, batch):
    for _ in range(WARMUP):
        model(batch)

    measurements = []

    for _ in range(REPETITIONS):
        start = time.perf_counter_ns()

        model(batch)

        end = time.perf_counter_ns()

        measurements.append(
            (end - start) / 1_000_000
        )

    return np.asarray(
        measurements,
        dtype=np.float64
    )


def create_plots(summary):
    batch_sizes = summary["batch_size"]

    # Throughput scaling
    plt.figure(figsize=(10, 6))

    plt.errorbar(
        batch_sizes,
        summary["throughput_samples_per_second"],
        yerr=summary["throughput_std"],
        marker="o",
        linewidth=2,
        capsize=4,
        color="steelblue"
    )

    plt.xscale("log", base=2)
    plt.xticks(batch_sizes, batch_sizes)

    plt.xlabel("Batch size")
    plt.ylabel("Throughput (samples/second)")
    plt.title("Throughput versus Batch Size")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS / "task3_throughput_scaling.png",
        dpi=200
    )

    plt.close()

    # Batch latency percentiles
    plt.figure(figsize=(10, 6))

    for metric, label in [
        ("p50_ms", "p50"),
        ("p95_ms", "p95"),
        ("p99_ms", "p99")
    ]:
        plt.plot(
            batch_sizes,
            summary[metric],
            marker="o",
            label=label
        )

    plt.xscale("log", base=2)
    plt.xticks(batch_sizes, batch_sizes)

    plt.xlabel("Batch size")
    plt.ylabel("Batch latency (ms)")
    plt.title("Batch Size versus Latency Percentiles")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS / "task3_batch_latency.png",
        dpi=200
    )

    plt.close()

    # Amortized processing time per sample
    plt.figure(figsize=(10, 6))

    plt.plot(
        batch_sizes,
        summary["mean_ms_per_sample"],
        marker="o",
        color="seagreen",
        linewidth=2
    )

    plt.xscale("log", base=2)
    plt.xticks(batch_sizes, batch_sizes)

    plt.xlabel("Batch size")
    plt.ylabel("Amortized time per sample (ms)")
    plt.title("Processing Time per Sample")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS / "task3_latency_per_sample.png",
        dpi=200
    )

    plt.close()

    # Throughput speedup
    plt.figure(figsize=(10, 6))

    plt.plot(
        batch_sizes,
        summary["throughput_speedup"],
        marker="o",
        label="Measured throughput speedup"
    )

    plt.plot(
        batch_sizes,
        batch_sizes,
        linestyle="--",
        color="gray",
        label="Ideal linear scaling"
    )

    plt.xscale("log", base=2)
    plt.yscale("log", base=2)
    plt.xticks(batch_sizes, batch_sizes)

    plt.xlabel("Batch size")
    plt.ylabel("Throughput speedup")
    plt.title("Measured versus Ideal Batch Scaling")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS / "task3_throughput_speedup.png",
        dpi=200
    )

    plt.close()


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)

    configure_environment()

    print("Starting batch throughput benchmark...")
    print(f"CPU threads: {torch.get_num_threads()}")
    print(f"Random seed: {SEED}")
    print(f"Warm-up: {WARMUP}")
    print(f"Repetitions: {REPETITIONS}")
    print(f"Rounds: {ROUNDS}")

    model = load_model()
    batches = prepare_batches()

    raw_records = []
    round_records = []

    rng = random.Random(SEED)

    for round_id in range(1, ROUNDS + 1):

        print(f"\nBenchmark round {round_id}/{ROUNDS}")

        order = BATCH_SIZES.copy()
        rng.shuffle(order)

        for batch_size in order:

            batch = batches[batch_size]

            values = benchmark_batch(
                model,
                batch
            )

            mean_latency = float(values.mean())

            throughput = float(
                batch_size * len(values)
                / (values.sum() / 1000)
            )

            round_records.append({
                "round": round_id,
                "batch_size": batch_size,
                "mean_ms": mean_latency,
                "p50_ms": float(
                    np.percentile(values, 50)
                ),
                "p95_ms": float(
                    np.percentile(values, 95)
                ),
                "p99_ms": float(
                    np.percentile(values, 99)
                ),
                "throughput_samples_per_second":
                    throughput
            })

            for repetition, latency in enumerate(
                values, start=1
            ):
                raw_records.append({
                    "round": round_id,
                    "batch_size": batch_size,
                    "repetition": repetition,
                    "latency_ms": latency
                })

            print(
                f"Batch {batch_size:3d} | "
                f"Latency: {mean_latency:.4f} ms | "
                f"Throughput: {throughput:.2f} samples/s"
            )

    raw_df = pd.DataFrame(raw_records)
    rounds_df = pd.DataFrame(round_records)

    expected_count = (
        len(BATCH_SIZES)
        * REPETITIONS
        * ROUNDS
    )

    assert len(raw_df) == expected_count

    assert (
        raw_df.groupby(
            ["round", "batch_size"]
        ).size() == REPETITIONS
    ).all()

    summary_records = []

    for batch_size in BATCH_SIZES:

        group = raw_df[
            raw_df["batch_size"] == batch_size
        ]

        values = group["latency_ms"].to_numpy()

        round_values = rounds_df.loc[
            rounds_df["batch_size"] == batch_size,
            "throughput_samples_per_second"
        ]

        mean_latency = float(values.mean())

        throughput = float(
            batch_size * len(values)
            / (values.sum() / 1000)
        )

        summary_records.append({
            "batch_size": batch_size,
            "measurements": len(values),
            "mean_batch_latency_ms": mean_latency,
            "p50_ms": float(np.percentile(values, 50)),
            "p95_ms": float(np.percentile(values, 95)),
            "p99_ms": float(np.percentile(values, 99)),
            "mean_ms_per_sample":
                mean_latency / batch_size,
            "throughput_samples_per_second":
                throughput,
            "throughput_std": float(
                round_values.std(ddof=1)
            )
        })

    summary = pd.DataFrame(summary_records)

    baseline_throughput = float(
        summary.loc[
            summary["batch_size"] == 1,
            "throughput_samples_per_second"
        ].iloc[0]
    )

    summary["throughput_speedup"] = (
        summary["throughput_samples_per_second"]
        / baseline_throughput
    )

    summary["scaling_efficiency_percent"] = (
        summary["throughput_speedup"]
        / summary["batch_size"]
        * 100
    )

    summary["throughput_gain_percent"] = (
        summary["throughput_samples_per_second"]
        .pct_change() * 100
    )

    best_index = (
        summary["throughput_samples_per_second"]
        .idxmax()
    )

    best_batch_size = int(
        summary.loc[best_index, "batch_size"]
    )

    best_throughput = float(
        summary.loc[
            best_index,
            "throughput_samples_per_second"
        ]
    )

    # A plateau candidate is defined as a throughput
    # increase of less than 5% over the preceding size.
    plateau_candidates = summary[
        summary["throughput_gain_percent"].notna()
        & (summary["throughput_gain_percent"] < 5)
    ]

    if len(plateau_candidates) > 0:
        first_plateau = int(
            plateau_candidates.iloc[0]["batch_size"]
        )
    else:
        first_plateau = None

    near_peak = summary[
        summary["throughput_samples_per_second"]
        >= 0.95 * best_throughput
    ]

    smallest_near_peak_batch = int(
        near_peak.iloc[0]["batch_size"]
    )

    final_summary = {
        "seed": SEED,
        "cpu_threads": torch.get_num_threads(),
        "warmup_iterations": WARMUP,
        "repetitions_per_round": REPETITIONS,
        "independent_rounds": ROUNDS,
        "batch_sizes": BATCH_SIZES,
        "total_measurements": len(raw_df),
        "best_batch_size": best_batch_size,
        "best_throughput_samples_per_second":
            best_throughput,
        "maximum_throughput_speedup":
            best_throughput / baseline_throughput,
        "plateau_gain_threshold_percent": 5,
        "first_diminishing_gain_batch":
            first_plateau,
        "smallest_batch_within_95_percent_of_peak":
            smallest_near_peak_batch,
        "precision": "FP32",
        "device": "CPU"
    }

    raw_df.to_csv(
        RESULTS / "task3_raw_measurements.csv",
        index=False
    )

    rounds_df.to_csv(
        RESULTS / "task3_benchmark_rounds.csv",
        index=False
    )

    summary.to_csv(
        RESULTS / "task3_throughput_results.csv",
        index=False
    )

    with open(
        RESULTS / "task3_summary.json",
        "w"
    ) as file:
        json.dump(
            final_summary,
            file,
            indent=4
        )

    create_plots(summary)

    print("\nFinal Throughput Results:")

    print(
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\nThroughput Summary:")
    print(json.dumps(final_summary, indent=4))

    print(
        "\nThroughput benchmark completed successfully."
    )


if __name__ == "__main__":
    main()
