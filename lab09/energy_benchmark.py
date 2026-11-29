
import json
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from codecarbon import OfflineEmissionsTracker

from model import TeacherCNN

from latency_benchmark import (
    ROOT,
    RESULTS,
    SEED,
    WARMUP,
    configure_environment,
    load_model,
    load_sample
)


COUNTRY = "POL"
TRAIN_SAMPLES = 10000
TRAIN_BATCH_SIZE = 64
TRAIN_EPOCHS = 1
INFERENCE_REPETITIONS = 50000
MEASUREMENT_INTERVAL = 1


def create_tracker(name):

    output_file = f"task6_{name}_emissions.csv"

    output_path = RESULTS / output_file

    if output_path.exists():
        output_path.unlink()

    return OfflineEmissionsTracker(
        country_iso_code=COUNTRY,
        project_name=f"Lab9_{name}",
        measure_power_secs=MEASUREMENT_INTERVAL,
        output_dir=str(RESULTS),
        output_file=output_file,
        tracking_mode="machine",
        log_level="info",
        save_to_file=True,
        save_to_api=False
    )


def prepare_training_loader():

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    dataset = datasets.FashionMNIST(
        root=str(ROOT / "data"),
        train=True,
        download=True,
        transform=transform
    )

    rng = np.random.default_rng(SEED)

    indices = rng.choice(
        len(dataset),
        size=TRAIN_SAMPLES,
        replace=False
    )

    subset = Subset(
        dataset,
        indices.tolist()
    )

    generator = torch.Generator()
    generator.manual_seed(SEED)

    loader = DataLoader(
        subset,
        batch_size=TRAIN_BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=generator
    )

    pd.DataFrame({
        "sample_index": indices
    }).to_csv(
        RESULTS / "task6_training_indices.csv",
        index=False
    )

    return loader


def read_emissions(name, duration, samples):

    path = RESULTS / f"task6_{name}_emissions.csv"

    if not path.exists():
        raise RuntimeError(
            f"CodeCarbon output not found: {path}"
        )

    df = pd.read_csv(path)

    row = df.iloc[-1]

    energy = float(row["energy_consumed"])
    emissions = float(row["emissions"])

    result = {
        "workload": name,
        "workload_duration_seconds": duration,
        "tracker_duration_seconds": float(
            row["duration"]
        ),
        "processed_samples": samples,
        "energy_kwh": energy,
        "energy_wh": energy * 1000,
        "emissions_kg_co2eq": emissions,
        "emissions_g_co2eq": emissions * 1000,
        "energy_joules_per_sample": (
            energy * 3600000 / samples
        ),
        "emissions_mg_per_sample": (
            emissions * 1000000 / samples
        ),
        "cpu_energy_kwh": float(
            row.get("cpu_energy", 0)
        ),
        "gpu_energy_kwh": float(
            row.get("gpu_energy", 0)
        ),
        "ram_energy_kwh": float(
            row.get("ram_energy", 0)
        ),
        "cpu_power_w": float(
            row.get("cpu_power", 0)
        ),
        "ram_power_w": float(
            row.get("ram_power", 0)
        ),
        "estimated_carbon_intensity_g_per_kwh": (
            emissions * 1000 / energy
            if energy > 0 else None
        ),
        "country_iso_code": COUNTRY,
        "tracking_mode": "machine",
        "cpu_model": str(
            row.get("cpu_model", "Unknown")
        )
    }

    for field in [
        "cpu_power_method",
        "cpu_power_source",
        "codecarbon_version"
    ]:
        if field in row.index:
            result[field] = str(row[field])

    assert np.isfinite(energy)
    assert np.isfinite(emissions)
    assert energy >= 0
    assert emissions >= 0

    return result


def run_training():

    print("\nStarting training energy experiment...")

    loader = prepare_training_loader()

    torch.manual_seed(SEED)

    # Separate model: the Lab 8 checkpoint
    # will not be modified.
    model = TeacherCNN().cpu()
    model.train()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    criterion = nn.CrossEntropyLoss()

    tracker = create_tracker("training")

    total_samples = 0
    total_loss = 0.0
    correct = 0

    tracker.start()
    start = time.perf_counter()

    try:

        for epoch in range(TRAIN_EPOCHS):

            for batch_index, (images, labels) in enumerate(
                loader, start=1
            ):

                optimizer.zero_grad()

                outputs = model(images)

                loss = criterion(outputs, labels)

                loss.backward()
                optimizer.step()

                batch_size = labels.size(0)

                total_samples += batch_size

                total_loss += (
                    loss.item() * batch_size
                )

                correct += (
                    outputs.argmax(dim=1) == labels
                ).sum().item()

                if batch_index % 25 == 0:

                    print(
                        f"Epoch {epoch + 1} | "
                        f"Batch {batch_index}/{len(loader)} | "
                        f"Loss: {loss.item():.4f}"
                    )

    finally:
        duration = time.perf_counter() - start
        tracker.stop()

    result = read_emissions(
        "training",
        duration,
        total_samples
    )

    result.update({
        "epochs": TRAIN_EPOCHS,
        "batch_size": TRAIN_BATCH_SIZE,
        "optimizer": "Adam",
        "learning_rate": 0.001,
        "mean_training_loss": (
            total_loss / total_samples
        ),
        "training_accuracy": (
            correct / total_samples
        )
    })

    assert total_samples == (
        TRAIN_SAMPLES * TRAIN_EPOCHS
    )

    print("\nTraining energy results:")
    print(json.dumps(result, indent=4))

    return result


@torch.inference_mode()
def run_inference():

    print("\nStarting inference energy experiment...")

    model = load_model()
    sample, sample_index, label = load_sample()

    for _ in range(WARMUP):
        model(sample)

    tracker = create_tracker("inference")

    tracker.start()
    start = time.perf_counter()

    try:

        for iteration in range(
            1, INFERENCE_REPETITIONS + 1
        ):

            model(sample)

            if iteration % 10000 == 0:
                print(
                    f"Inference: "
                    f"{iteration}/{INFERENCE_REPETITIONS}"
                )

    finally:
        duration = time.perf_counter() - start
        tracker.stop()

    result = read_emissions(
        "inference",
        duration,
        INFERENCE_REPETITIONS
    )

    result.update({
        "batch_size": 1,
        "sample_index": sample_index,
        "warmup_iterations": WARMUP,
        "throughput_samples_per_second": (
            INFERENCE_REPETITIONS / duration
        )
    })

    print("\nInference energy results:")
    print(json.dumps(result, indent=4))

    return result


def create_plots(df):

    comparisons = [
        (
            "energy_wh",
            "Energy (Wh)",
            "Training versus Inference Energy",
            "task6_energy_comparison.png"
        ),
        (
            "emissions_g_co2eq",
            "Estimated emissions (gCO2eq)",
            "Training versus Inference Carbon",
            "task6_carbon_comparison.png"
        ),
        (
            "energy_joules_per_sample",
            "Estimated energy per sample (J)",
            "Energy per Processed Sample",
            "task6_energy_per_sample.png"
        ),
        (
            "workload_duration_seconds",
            "Duration (seconds)",
            "Training versus Inference Duration",
            "task6_duration_comparison.png"
        )
    ]

    for column, ylabel, title, filename in comparisons:

        plt.figure(figsize=(8, 5))

        bars = plt.bar(
            df["workload"],
            df[column],
            color=["steelblue", "seagreen"]
        )

        plt.bar_label(
            bars,
            fmt="%.6g",
            padding=4
        )

        plt.ylabel(ylabel)
        plt.title(title)

        plt.ylim(
            0,
            max(
                float(df[column].max()) * 1.2,
                1e-12
            )
        )

        plt.tight_layout()

        plt.savefig(
            RESULTS / filename,
            dpi=200
        )

        plt.close()


def main():

    RESULTS.mkdir(
        parents=True,
        exist_ok=True
    )

    configure_environment()

    print("Starting energy and carbon estimation...")
    print("Processor: Apple M2")
    print(f"CPU threads: {torch.get_num_threads()}")
    print(f"Country: {COUNTRY}")
    print(f"Training samples: {TRAIN_SAMPLES}")
    print(f"Training epochs: {TRAIN_EPOCHS}")
    print(
        f"Inference repetitions: "
        f"{INFERENCE_REPETITIONS}"
    )
    print(
        f"Power sampling interval: "
        f"{MEASUREMENT_INTERVAL} second"
    )

    training = run_training()

    inference = run_inference()

    df = pd.DataFrame([
        training,
        inference
    ])

    df.to_csv(
        RESULTS / "task6_energy_comparison.csv",
        index=False
    )

    summary = {
        "processor": "Apple M2",
        "device": "CPU",
        "precision": "FP32",
        "seed": SEED,
        "cpu_threads": torch.get_num_threads(),
        "country_iso_code": COUNTRY,
        "tracking_mode": "machine",
        "power_sampling_interval_seconds":
            MEASUREMENT_INTERVAL,
        "training": training,
        "inference": inference,
        "limitations": [
            "CodeCarbon estimates energy and carbon.",
            "No external power meter was used.",
            "Apple Silicon CPU power may be estimated from CPU load.",
            "Machine tracking includes other system activity.",
            "Offline carbon intensity is a country-level reference.",
            "Training and inference process different workloads.",
            "Repeated inference uses one fixed normalized sample.",
            "Training uses a subset of Fashion-MNIST.",
            "Data loading during training is included.",
            "Dataset loading and inference warm-up are excluded from inference tracking.",
            "Energy measurements are separate from latency benchmarks."
        ],
        "reference": (
            "https://docs.codecarbon.io/3.3/"
            "explanation/methodology/"
        )
    }

    with open(
        RESULTS / "task6_summary.json",
        "w"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )

    create_plots(df)

    print("\nFinal Energy Comparison:")

    print(
        df[
            [
                "workload",
                "processed_samples",
                "workload_duration_seconds",
                "energy_kwh",
                "emissions_kg_co2eq",
                "energy_joules_per_sample"
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.9f}"
        )
    )

    print(
        "\nEnergy and carbon estimation "
        "completed successfully."
    )


if __name__ == "__main__":
    main()
