
import os
import sys
import json
import random
import time
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from model import TeacherCNN


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
CHECKPOINT = ROOT / "checkpoints" / "teacher_baseline.pt"

SEED = 42
WARMUP = 10
REPETITIONS = 100
ROUNDS = 5
THREADS = 1


def configure_environment():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)


def load_model():
    model = TeacherCNN()

    state_dict = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.cpu()
    model.eval()

    return model


def load_sample():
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
    index = int(rng.integers(0, len(dataset)))

    image, label = dataset[index]

    return image.unsqueeze(0).contiguous(), index, label


@torch.inference_mode()
def measure_once(model, sample):
    start = time.perf_counter_ns()

    model(sample)

    end = time.perf_counter_ns()

    return (end - start) / 1_000_000


def calculate_statistics(values):
    values = np.asarray(values, dtype=np.float64)

    return {
        "measurements": len(values),
        "mean_ms": float(np.mean(values)),
        "std_ms": float(np.std(values, ddof=1)),
        "min_ms": float(np.min(values)),
        "max_ms": float(np.max(values)),
        "p50_ms": float(np.percentile(values, 50)),
        "p95_ms": float(np.percentile(values, 95)),
        "p99_ms": float(np.percentile(values, 99)),
        "throughput_samples_per_second": float(
            1000 / np.mean(values)
        )
    }


def run_worker():
    configure_environment()

    sample, sample_index, label = load_sample()

    start = time.perf_counter_ns()
    model = load_model()
    model_loading_ms = (
        time.perf_counter_ns() - start
    ) / 1_000_000

    # First inference before warm-up.
    cold_start_ms = measure_once(model, sample)

    warmup_times = []

    for _ in range(WARMUP):
        warmup_times.append(measure_once(model, sample))

    measurements = []

    for _ in range(REPETITIONS):
        measurements.append(measure_once(model, sample))

    result = {
        "sample_index": sample_index,
        "label": label,
        "model_loading_ms": model_loading_ms,
        "cold_start_ms": cold_start_ms,
        "warmup_times": warmup_times,
        "measurements": measurements
    }

    print(json.dumps(result))


def create_plots(raw_df, rounds_df, warmup_df):
    values = raw_df["latency_ms"].to_numpy()

    # Latency distribution
    plt.figure(figsize=(9, 5))

    plt.hist(
        values,
        bins=30,
        color="steelblue",
        edgecolor="white",
        alpha=0.85
    )

    for percentile, color in [
        (50, "green"),
        (95, "orange"),
        (99, "red")
    ]:
        value = np.percentile(values, percentile)

        plt.axvline(
            value,
            color=color,
            linestyle="--",
            label=f"p{percentile}: {value:.4f} ms"
        )

    plt.xlabel("Inference latency (ms)")
    plt.ylabel("Frequency")
    plt.title("Fashion-MNIST CNN Latency Distribution")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        RESULTS / "task2_latency_histogram.png",
        dpi=200
    )

    plt.close()

    # Percentile comparison
    labels = ["p50", "p95", "p99"]

    percentiles = [
        np.percentile(values, 50),
        np.percentile(values, 95),
        np.percentile(values, 99)
    ]

    plt.figure(figsize=(8, 5))

    bars = plt.bar(
        labels,
        percentiles,
        color=["steelblue", "orange", "indianred"]
    )

    plt.bar_label(bars, fmt="%.4f", padding=3)
    plt.ylabel("Latency (ms)")
    plt.title("Inference Latency Percentiles")
    plt.ylim(0, max(percentiles) * 1.2)
    plt.tight_layout()

    plt.savefig(
        RESULTS / "task2_latency_percentiles.png",
        dpi=200
    )

    plt.close()

    # Cold-start comparison
    x = np.arange(len(rounds_df))
    width = 0.35

    plt.figure(figsize=(9, 5))

    plt.bar(
        x - width / 2,
        rounds_df["cold_start_ms"],
        width,
        label="First inference",
        color="indianred"
    )

    plt.bar(
        x + width / 2,
        rounds_df["p50_ms"],
        width,
        label="Steady-state p50",
        color="steelblue"
    )

    plt.xticks(x, rounds_df["round"])
    plt.xlabel("Independent benchmark round")
    plt.ylabel("Latency (ms)")
    plt.title("Cold Start versus Steady-State Inference")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        RESULTS / "task2_cold_start_comparison.png",
        dpi=200
    )

    plt.close()

    # Warm-up behavior
    plt.figure(figsize=(9, 5))

    for round_id, group in warmup_df.groupby("round"):
        plt.plot(
            group["iteration"],
            group["latency_ms"],
            marker="o",
            label=f"Round {round_id}"
        )

    plt.xlabel("Iteration (0 = first inference)")
    plt.ylabel("Latency (ms)")
    plt.title("Cold-Start and Warm-Up Behavior")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        RESULTS / "task2_warmup_behavior.png",
        dpi=200
    )

    plt.close()


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)

    print("Starting latency benchmark...")
    print(f"Random seed: {SEED}")
    print(f"CPU threads: {THREADS}")
    print(f"Warm-up iterations: {WARMUP}")
    print(f"Repetitions per round: {REPETITIONS}")
    print(f"Independent rounds: {ROUNDS}")

    raw_records = []
    round_records = []
    warmup_records = []

    for round_id in range(1, ROUNDS + 1):

        print(f"\nBenchmark round {round_id}/{ROUNDS}")

        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = str(THREADS)
        env["MKL_NUM_THREADS"] = str(THREADS)
        env["VECLIB_MAXIMUM_THREADS"] = str(THREADS)

        # A fresh Python process for each cold start.
        process = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker"
            ],
            capture_output=True,
            text=True,
            check=True,
            env=env
        )

        result = json.loads(
            process.stdout.strip().splitlines()[-1]
        )

        statistics = calculate_statistics(
            result["measurements"]
        )

        statistics.update({
            "round": round_id,
            "cold_start_ms": result["cold_start_ms"],
            "model_loading_ms": result["model_loading_ms"],
            "sample_index": result["sample_index"],
            "cold_start_ratio": (
                result["cold_start_ms"]
                / statistics["p50_ms"]
            )
        })

        round_records.append(statistics)

        for repetition, latency in enumerate(
            result["measurements"], start=1
        ):
            raw_records.append({
                "round": round_id,
                "repetition": repetition,
                "latency_ms": latency
            })

        warmup_records.append({
            "round": round_id,
            "iteration": 0,
            "latency_ms": result["cold_start_ms"]
        })

        for iteration, latency in enumerate(
            result["warmup_times"], start=1
        ):
            warmup_records.append({
                "round": round_id,
                "iteration": iteration,
                "latency_ms": latency
            })

        print(
            f"Cold start: "
            f"{result['cold_start_ms']:.4f} ms"
        )

        print(f"p50: {statistics['p50_ms']:.4f} ms")
        print(f"p95: {statistics['p95_ms']:.4f} ms")
        print(f"p99: {statistics['p99_ms']:.4f} ms")

    raw_df = pd.DataFrame(raw_records)
    rounds_df = pd.DataFrame(round_records)
    warmup_df = pd.DataFrame(warmup_records)

    assert len(raw_df) == ROUNDS * REPETITIONS

    assert (
        raw_df.groupby("round").size() == REPETITIONS
    ).all()

    assert rounds_df["sample_index"].nunique() == 1

    summary = calculate_statistics(
        raw_df["latency_ms"].to_numpy()
    )

    summary.update({
        "seed": SEED,
        "cpu_threads": THREADS,
        "warmup_iterations": WARMUP,
        "repetitions_per_round": REPETITIONS,
        "independent_rounds": ROUNDS,
        "batch_size": 1,
        "precision": "FP32",
        "device": "CPU",
        "median_cold_start_ms": float(
            rounds_df["cold_start_ms"].median()
        ),
        "median_model_loading_ms": float(
            rounds_df["model_loading_ms"].median()
        ),
        "median_cold_start_ratio": float(
            rounds_df["cold_start_ratio"].median()
        ),
        "round_p50_std_ms": float(
            rounds_df["p50_ms"].std(ddof=1)
        )
    })

    raw_df.to_csv(
        RESULTS / "task2_raw_latency.csv",
        index=False
    )

    rounds_df.to_csv(
        RESULTS / "task2_benchmark_rounds.csv",
        index=False
    )

    warmup_df.to_csv(
        RESULTS / "task2_warmup_measurements.csv",
        index=False
    )

    with open(
        RESULTS / "task2_latency_summary.json",
        "w"
    ) as file:
        json.dump(summary, file, indent=4)

    create_plots(raw_df, rounds_df, warmup_df)

    print("\nFinal Latency Statistics:")
    print(json.dumps(summary, indent=4))

    print("\nLatency benchmark completed successfully.")


if __name__ == "__main__":
    if "--worker" in sys.argv:
        run_worker()
    else:
        main()
