
import copy
import random
import json

import torch
import torch.nn as nn
import pandas as pd
import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

from torch.ao.quantization import (
    QuantStub,
    DeQuantStub,
    get_default_qconfig,
    fuse_modules,
    prepare,
    convert
)

from dynamic_quantization import (
    SEED,
    BACKEND,
    RESULTS,
    CHECKPOINTS,
    BENCHMARK_ROUNDS,
    set_seed,
    get_test_loader,
    load_baseline,
    evaluate,
    benchmark_latency,
    save_model
)


CALIBRATION_SAMPLES = 500


class QuantizableTeacher(nn.Module):

    def __init__(self, model):
        super().__init__()

        self.quant = QuantStub()

        self.features = copy.deepcopy(
            model.features
        )

        self.classifier = copy.deepcopy(
            model.classifier
        )

        self.dequant = DeQuantStub()

    def forward(self, x):
        x = self.quant(x)
        x = self.features(x)
        x = self.classifier(x)
        x = self.dequant(x)

        return x

    def fuse_model(self):
        fuse_modules(
            self.features,
            [
                ["0", "1"],
                ["3", "4"],
                ["6", "7"]
            ],
            inplace=True
        )

        fuse_modules(
            self.classifier,
            [["1", "2"]],
            inplace=True
        )


def get_calibration_loader():

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    dataset = datasets.FashionMNIST(
        root="data",
        train=True,
        download=True,
        transform=transform
    )

    generator = torch.Generator()
    generator.manual_seed(SEED)

    indices = torch.randperm(
        len(dataset),
        generator=generator
    )[:CALIBRATION_SAMPLES].tolist()

    subset = Subset(dataset, indices)

    pd.DataFrame({
        "training_index": indices,
        "class_label": [
            int(dataset.targets[i])
            for i in indices
        ]
    }).to_csv(
        RESULTS / "task3_calibration_samples.csv",
        index=False
    )

    distribution = pd.Series([
        int(dataset.targets[i])
        for i in indices
    ]).value_counts().sort_index()

    distribution.rename_axis(
        "class_label"
    ).reset_index(
        name="sample_count"
    ).to_csv(
        RESULTS / "task3_calibration_distribution.csv",
        index=False
    )

    print("\nCalibration class distribution:")
    print(distribution.to_string())

    return DataLoader(
        subset,
        batch_size=50,
        shuffle=False,
        num_workers=0
    )


def prepare_static_model(baseline):

    model = QuantizableTeacher(baseline)
    model.cpu().eval()

    model.fuse_model()

    model.qconfig = get_default_qconfig(
        BACKEND
    )

    prepare(model, inplace=True)

    return model


@torch.inference_mode()
def calibrate(model, loader):

    model.eval()

    total = 0

    for images, _ in loader:
        model(images)
        total += images.size(0)

    assert total == CALIBRATION_SAMPLES

    return total


def main():

    set_seed()

    torch.set_num_threads(1)

    if BACKEND not in torch.backends.quantized.supported_engines:
        raise RuntimeError(
            f"Backend unavailable: {BACKEND}"
        )

    torch.backends.quantized.engine = BACKEND

    print("Starting static quantization study...")
    print(f"Backend: {BACKEND}")
    print(f"PyTorch: {torch.__version__}")

    baseline = load_baseline()

    test_loader = get_test_loader()

    calibration_loader = (
        get_calibration_loader()
    )

    print("\nPreparing model...")

    prepared_model = prepare_static_model(
        baseline
    )

    print("\nCalibrating model...")

    sample_count = calibrate(
        prepared_model,
        calibration_loader
    )

    print(
        f"Calibration completed: "
        f"{sample_count} training images"
    )

    print("\nConverting to static INT8...")

    static_model = convert(
        prepared_model,
        inplace=False
    )

    static_model.eval()

    print("\nQuantized architecture:")
    print(static_model)

    conv_layers = [
        name
        for name, module in static_model.named_modules()
        if isinstance(
            module,
            torch.ao.nn.quantized.Conv2d
        )
    ]

    linear_layers = [
        name
        for name, module in static_model.named_modules()
        if isinstance(
            module,
            torch.ao.nn.quantized.Linear
        )
    ]

    print("\nQuantized convolution layers:")
    print(conv_layers)

    print("\nQuantized linear layers:")
    print(linear_layers)

    if not conv_layers or not linear_layers:
        raise RuntimeError(
            "Expected quantized layers not found."
        )

    metadata = {
        "backend": BACKEND,
        "seed": SEED,
        "calibration_samples": sample_count,
        "calibration_source": "Fashion-MNIST training split",
        "quantized_conv_layers": conv_layers,
        "quantized_linear_layers": linear_layers
    }

    with open(
        RESULTS / "task3_calibration_metadata.json",
        "w"
    ) as file:
        json.dump(metadata, file, indent=4)

    models = {
        "baseline_fp32": baseline,
        "static_int8": static_model
    }

    sizes = {
        "baseline_fp32": save_model(
            baseline,
            "baseline_fp32.pt"
        ),
        "static_int8": save_model(
            static_model,
            "static_int8.pt"
        )
    }

    sample = next(iter(test_loader))[0][:1]

    # Verify checkpoint reload.
    restored = copy.deepcopy(static_model)

    restored.load_state_dict(
        torch.load(
            CHECKPOINTS / "static_int8.pt",
            map_location="cpu",
            weights_only=True
        )
    )

    restored.eval()

    with torch.inference_mode():
        torch.testing.assert_close(
            restored(sample),
            static_model(sample),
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
        RESULTS / "task3_benchmark_rounds.csv",
        index=False
    )

    records = []

    for name in models:

        subset = benchmark_df[
            benchmark_df["model"] == name
        ]

        records.append({
            "model": name,
            "backend": BACKEND,
            "calibration_samples": (
                0 if name == "baseline_fp32"
                else sample_count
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
        RESULTS / "task3_static_quantization_results.csv",
        index=False
    )

    labels = [
        "FP32 Baseline",
        "Static INT8"
    ]

    charts = [
        (
            df["accuracy"] * 100,
            "Test Accuracy (%)",
            "Static Quantization Accuracy",
            "task3_accuracy_comparison.png"
        ),
        (
            df["size_mib"],
            "Model Size (MiB)",
            "Static Quantization Model Size",
            "task3_size_comparison.png"
        ),
        (
            df["median_latency_ms"],
            "Median Latency (ms)",
            "Static Quantization Latency",
            "task3_latency_comparison.png"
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

    distribution = pd.read_csv(
        RESULTS / "task3_calibration_distribution.csv"
    )

    plt.figure(figsize=(9, 5))

    plt.bar(
        distribution["class_label"],
        distribution["sample_count"]
    )

    plt.xticks(range(10))
    plt.xlabel("Fashion-MNIST Class")
    plt.ylabel("Number of Calibration Samples")
    plt.title("Calibration Dataset Class Distribution")
    plt.tight_layout()

    plt.savefig(
        RESULTS / "task3_calibration_distribution.png",
        dpi=200
    )

    plt.close()

    print("\nFinal Static Quantization Results:")

    print(
        df[[
            "model",
            "accuracy",
            "size_mib",
            "median_latency_ms",
            "compression_ratio",
            "size_reduction_percent",
            "speedup",
            "accuracy_change_pp"
        ]].to_string(index=False)
    )

    print(
        "\nStatic quantization study "
        "completed successfully."
    )


if __name__ == "__main__":
    main()
