import json
from pathlib import Path

import torch
import httpx
import numpy as np
from torchvision import datasets, transforms

from drift_detection import detect_drift

BASE_DIR = Path(__file__).resolve().parent

SEED = 42
SAMPLES = 200
SHIFT = 0.8

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

dataset = datasets.FashionMNIST(
    root=str(BASE_DIR / "data"),
    train=False,
    download=False,
    transform=transform
)

generator = torch.Generator().manual_seed(SEED)

indices = torch.randperm(
    len(dataset),
    generator=generator
)[:SAMPLES].tolist()

def send_requests(client, shifted=False):
    correct = 0
    confidence_values = []

    for count, index in enumerate(indices, start=1):
        image, label = dataset[index]

        if shifted:
            image = torch.clamp(
                image + SHIFT,
                min=-1.0,
                max=1.0
            )

        response = client.post(
            "/predict",
            json={
                "image": image.squeeze(0).tolist()
            }
        )

        response.raise_for_status()

        result = response.json()

        correct += int(
            result["predicted_class"] == label
        )

        confidence_values.append(
            result["confidence"]
        )

        if count % 50 == 0:
            print(f"Requests completed: {count}/{SAMPLES}")

    return {
        "requests": SAMPLES,
        "correct_predictions": correct,
        "accuracy": correct / SAMPLES,
        "mean_confidence": float(
            np.mean(confidence_values)
        )
    }

with httpx.Client(
    base_url="http://127.0.0.1:8000",
    timeout=30
) as client:

    print("\n=== NORMAL INPUT TEST ===")

    normal_metrics = send_requests(
        client,
        shifted=False
    )

    normal_drift = detect_drift("normal_input")

    print("\n=== SHIFTED INPUT TEST ===")

    shifted_metrics = send_requests(
        client,
        shifted=True
    )

    shifted_drift = detect_drift("shifted_input")

results = {
    "seed": SEED,
    "samples_per_scenario": SAMPLES,
    "pixel_shift": SHIFT,
    "test_indices": indices,
    "normal_input": {
        "metrics": normal_metrics,
        "drift": normal_drift
    },
    "shifted_input": {
        "metrics": shifted_metrics,
        "drift": shifted_drift
    },
    "accuracy_drop_percentage_points": (
        normal_metrics["accuracy"]
        - shifted_metrics["accuracy"]
    ) * 100
}

path = BASE_DIR / "results/drift_simulation.json"

path.write_text(json.dumps(results, indent=4))

print("\n=== DRIFT SIMULATION SUMMARY ===")

print("Normal accuracy:", normal_metrics["accuracy"])
print("Shifted accuracy:", shifted_metrics["accuracy"])

print(
    "Accuracy drop (percentage points):",
    results["accuracy_drop_percentage_points"]
)

print("\nResults saved to:", path)
print("Drift simulation completed.")
