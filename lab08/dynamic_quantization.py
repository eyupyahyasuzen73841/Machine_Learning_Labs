
import copy
import time
import random
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from model import TeacherCNN
from torch.ao.quantization import quantize_dynamic


SEED = 42
BACKEND = "qnnpack"
BATCH_SIZE = 128
WARMUP_RUNS = 50
BENCHMARK_RUNS = 300
BENCHMARK_ROUNDS = 3

CHECKPOINTS = Path("checkpoints")
RESULTS = Path("results")

CHECKPOINTS.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def get_test_loader():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    dataset = datasets.FashionMNIST(
        root="data",
        train=False,
        download=True,
        transform=transform
    )

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )


def load_baseline():
    model = TeacherCNN()

    state_dict = torch.load(
        CHECKPOINTS / "teacher_baseline.pt",
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state_dict)

    return model.cpu().eval()


@torch.inference_mode()
def evaluate(model, loader):
    model.eval()

    correct = 0
    total = 0
    loss_sum = 0.0

    criterion = nn.CrossEntropyLoss()

    for images, labels in loader:
        outputs = model(images)

        loss = criterion(outputs, labels)
        predictions = outputs.argmax(dim=1)

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

        loss_sum += (
            loss.item() * labels.size(0)
        )

    return {
        "accuracy": correct / total,
        "loss": loss_sum / total,
        "test_samples": total
    }


@torch.inference_mode()
def benchmark_latency(model, sample):
    model.eval()

    for _ in range(WARMUP_RUNS):
        model(sample)

    timings = []

    for _ in range(BENCHMARK_RUNS):
        start = time.perf_counter()

        model(sample)

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        timings.append(elapsed)

    return {
        "mean_latency_ms": float(np.mean(timings)),
        "median_latency_ms": float(np.median(timings)),
        "p95_latency_ms": float(np.percentile(timings, 95))
    }


def save_model(model, filename):
    path = CHECKPOINTS / filename

    torch.save(model.state_dict(), path)

    size_bytes = path.stat().st_size

    return {
        "size_bytes": size_bytes,
        "size_mib": size_bytes / (1024 ** 2)
    }


def create_dynamic_model(model):
    return quantize_dynamic(
        copy.deepcopy(model).cpu().eval(),
        {nn.Linear},
        dtype=torch.qint8,
        inplace=False
    )


def main():
    set_seed()

    torch.set_num_threads(1)

    supported = torch.backends.quantized.supported_engines

    if BACKEND not in supported:
        raise RuntimeError(
            f"Required backend unavailable: {BACKEND}"
        )

    torch.backends.quantized.engine = BACKEND

    print("Starting dynamic quantization study...")
    print(f"PyTorch version: {torch.__version__}")
    print(f"Quantization backend: {BACKEND}")
    print(f"CPU threads: {torch.get_num_threads()}")

    test_loader = get_test_loader()

    baseline = load_baseline()

    print("\nCreating INT8 dynamic model...")

    dynamic_model = create_dynamic_model(baseline)

    print("\nQuantized model architecture:")
    print(dynamic_model)

    quantized_layers = [
        name
        for name, module in dynamic_model.named_modules()
        if isinstance(
            module,
            torch.ao.nn.quantized.dynamic.Linear
        )
    ]

    if not quantized_layers:
        raise RuntimeError(
            "No dynamically quantized layers detected."
        )

    print("\nQuantized linear layers:")
    print(quantized_layers)

    models = {
        "baseline_fp32": baseline,
        "dynamic_int8": dynamic_model
    }

    sizes = {
        "baseline_fp32": save_model(
            baseline,
            "baseline_fp32.pt"
        ),
        "dynamic_int8": save_model(
            dynamic_model,
            "dynamic_int8.pt"
        )
    }

    # Verify that the saved quantized model can be restored.
    restored = create_dynamic_model(baseline)

    restored.load_state_dict(
        torch.load(
            CHECKPOINTS / "dynamic_int8.pt",
            map_location="cpu",
            weights_only=True
        )
    )

    restored.eval()

    sample = next(iter(test_loader))[0][:1]

    with torch.inference_mode():
        torch.testing.assert_close(
            restored(sample),
            dynamic_model(sample),
            rtol=0,
            atol=0
        )

    print("\nCheckpoint reload validation passed.")

    evaluations = {}

    for name, model in models.items():
        print(f"\nEvaluating {name}...")

        evaluations[name] = evaluate(
            model,
            test_loader
        )

        print(
            f"Test accuracy: "
            f"{evaluations[name]['accuracy']:.4f}"
        )

        print(
            f"Model size: "
            f"{sizes[name]['size_mib']:.4f} MiB"
        )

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
        RESULTS / "task2_benchmark_rounds.csv",
        index=False
    )

    records = []

    for name in models:
        subset = benchmark_df[
            benchmark_df["model"] == name
        ]

        records.append({
            "model": name,
            "precision": (
                "FP32"
                if name == "baseline_fp32"
                else "Mixed FP32/INT8"
            ),
            "backend": BACKEND,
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
        RESULTS / "task2_dynamic_quantization_results.csv",
        index=False
    )

    labels = [
        "FP32 Baseline",
        "Dynamic INT8"
    ]

    charts = [
        (
            df["accuracy"] * 100,
            "Test Accuracy (%)",
            "FP32 vs Dynamic INT8 Accuracy",
            "task2_accuracy_comparison.png"
        ),
        (
            df["size_mib"],
            "Model Size (MiB)",
            "FP32 vs Dynamic INT8 Model Size",
            "task2_size_comparison.png"
        ),
        (
            df["median_latency_ms"],
            "Median Latency (ms)",
            "FP32 vs Dynamic INT8 Latency",
            "task2_latency_comparison.png"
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

    print("\nFinal Dynamic Quantization Results:")

    print(
        df[
            [
                "model",
                "accuracy",
                "size_mib",
                "median_latency_ms",
                "compression_ratio",
                "size_reduction_percent",
                "speedup",
                "accuracy_change_pp"
            ]
        ].to_string(index=False)
    )

    print(
        "\nDynamic quantization study "
        "completed successfully."
    )


if __name__ == "__main__":
    main()
