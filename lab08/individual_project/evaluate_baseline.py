from pathlib import Path
import json
import time
import platform

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from tqdm import tqdm
from model import build_model
from data_pipeline import get_dataloaders

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
MODEL_PATH = BASE_DIR / "checkpoints" / "food_baseline.pt"

RESULTS_DIR.mkdir(exist_ok=True)

CPU_THREADS = 4
WARMUP_RUNS = 30
BENCHMARK_RUNS = 200

torch.set_num_threads(CPU_THREADS)

device = torch.device("cpu")

_, _, test_loader, classes = get_dataloaders()

checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=True
)

assert checkpoint["classes"] == classes

model = build_model(
    num_classes=len(classes),
    pretrained=False
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(device)
model.eval()

criterion = nn.CrossEntropyLoss()

predictions = []
targets = []
confidence_scores = []

total_loss = 0.0
top3_correct = 0

print("========== BASELINE TEST ==========")
print(f"Device: {device}")
print(f"Test samples: {len(test_loader.dataset)}")
print(f"Selected epoch: {checkpoint['epoch']}")

with torch.inference_mode():

    for images, labels in tqdm(
        test_loader,
        desc="Testing"
    ):

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * labels.size(0)

        probabilities = torch.softmax(
            outputs, dim=1
        )

        confidence, predicted = probabilities.max(dim=1)

        top3 = outputs.topk(3, dim=1).indices

        top3_correct += (
            top3 == labels.unsqueeze(1)
        ).any(dim=1).sum().item()

        predictions.extend(predicted.cpu().tolist())
        targets.extend(labels.cpu().tolist())
        confidence_scores.extend(
            confidence.cpu().tolist()
        )

accuracy = accuracy_score(targets, predictions)

macro_f1 = f1_score(
    targets,
    predictions,
    average="macro",
    zero_division=0
)

macro_precision = precision_score(
    targets,
    predictions,
    average="macro",
    zero_division=0
)

macro_recall = recall_score(
    targets,
    predictions,
    average="macro",
    zero_division=0
)

top3_accuracy = top3_correct / len(targets)

report = classification_report(
    targets,
    predictions,
    labels=list(range(len(classes))),
    target_names=classes,
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report).transpose().to_csv(
    RESULTS_DIR / "classification_report.csv"
)

pd.DataFrame({
    "actual_label": targets,
    "predicted_label": predictions,
    "actual_food": [classes[i] for i in targets],
    "predicted_food": [classes[i] for i in predictions],
    "confidence": confidence_scores,
    "correct": [
        actual == predicted
        for actual, predicted in zip(
            targets, predictions
        )
    ]
}).to_csv(
    RESULTS_DIR / "test_predictions.csv",
    index=False
)

# Confusion matrix

matrix = confusion_matrix(
    targets,
    predictions,
    labels=list(range(len(classes)))
)

fig, ax = plt.subplots(figsize=(16, 14))

display = ConfusionMatrixDisplay(
    confusion_matrix=matrix,
    display_labels=classes
)

display.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=90,
    values_format="d",
    colorbar=False
)

plt.title("Turkish Food Recognition - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "confusion_matrix.png",
    dpi=150
)

plt.close()

pd.DataFrame(
    matrix,
    index=classes,
    columns=classes
).to_csv(
    RESULTS_DIR / "confusion_matrix.csv"
)

# CPU inference benchmark

print("\n========== CPU BENCHMARK ==========")

sample, _ = test_loader.dataset[0]
sample = sample.unsqueeze(0).to(device)

latencies = []

with torch.inference_mode():

    for _ in range(WARMUP_RUNS):
        model(sample)

    for _ in range(BENCHMARK_RUNS):

        start = time.perf_counter_ns()

        model(sample)

        end = time.perf_counter_ns()

        latencies.append(
            (end - start) / 1_000_000
        )

latencies = np.array(latencies)

pd.DataFrame({
    "run": range(1, BENCHMARK_RUNS + 1),
    "latency_ms": latencies
}).to_csv(
    RESULTS_DIR / "baseline_benchmark.csv",
    index=False
)

plt.figure(figsize=(10, 6))

plt.hist(
    latencies,
    bins=30,
    edgecolor="black"
)

plt.xlabel("Inference Latency (ms)")
plt.ylabel("Frequency")
plt.title("FP32 CPU Inference Latency")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "inference_latency.png",
    dpi=150
)

plt.close()

model_size_mb = MODEL_PATH.stat().st_size / 1_000_000

metrics = {
    "architecture": "MobileNetV3-Small",
    "precision": "FP32",
    "selected_epoch": checkpoint["epoch"],
    "test_samples": len(targets),
    "number_of_classes": len(classes),
    "test_loss": total_loss / len(targets),
    "test_accuracy": float(accuracy),
    "top3_accuracy": float(top3_accuracy),
    "macro_f1": float(macro_f1),
    "macro_precision": float(macro_precision),
    "macro_recall": float(macro_recall),
    "correct_predictions": int(
        sum(a == b for a, b in zip(targets, predictions))
    ),
    "incorrect_predictions": int(
        sum(a != b for a, b in zip(targets, predictions))
    ),
    "model_size_mb": model_size_mb,
    "total_parameters": sum(
        p.numel() for p in model.parameters()
    ),
    "benchmark": {
        "device": "CPU",
        "platform": platform.platform(),
        "cpu_threads": CPU_THREADS,
        "batch_size": 1,
        "warmup_runs": WARMUP_RUNS,
        "timed_runs": BENCHMARK_RUNS,
        "mean_latency_ms": float(np.mean(latencies)),
        "median_latency_ms": float(np.median(latencies)),
        "p95_latency_ms": float(np.percentile(latencies, 95)),
        "p99_latency_ms": float(np.percentile(latencies, 99)),
        "std_latency_ms": float(np.std(latencies)),
        "min_latency_ms": float(np.min(latencies)),
        "max_latency_ms": float(np.max(latencies)),
        "scope": "model inference only"
    },
    "targets": {
        "accuracy_85_percent": bool(accuracy >= 0.85),
        "model_size_10_mb": bool(model_size_mb <= 10),
        "mean_latency_100_ms": bool(
            np.mean(latencies) <= 100
        )
    }
}

with open(
    BASE_DIR / "metrics.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(metrics, file, indent=4)

print("\n========== FINAL TEST RESULTS ==========")
print(json.dumps(metrics, indent=4))

print("\nBaseline evaluation completed.")
print("All results saved successfully.")