import json
from pathlib import Path

import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

from app import load_model, preprocess

BASE_DIR = Path(__file__).resolve().parents[1]

SEED = 42
TEST_SAMPLES = 1000
LAB8_ACCURACY = 0.924
THRESHOLD = LAB8_ACCURACY - 0.02

def test_accuracy_regression():
    torch.manual_seed(SEED)
    torch.set_num_threads(1)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    dataset = datasets.FashionMNIST(
        root=str(BASE_DIR / "data"),
        train=False,
        download=True,
        transform=transform
    )

    generator = torch.Generator().manual_seed(SEED)

    indices = torch.randperm(
        len(dataset),
        generator=generator
    )[:TEST_SAMPLES].tolist()

    subset = Subset(dataset, indices)

    loader = DataLoader(
        subset,
        batch_size=64,
        shuffle=False,
        num_workers=0
    )

    model = load_model()

    correct = 0
    total = 0

    with torch.inference_mode():
        for images, labels in loader:
            inputs = torch.cat([
                preprocess(image.squeeze(0).tolist())
                for image in images
            ], dim=0)

            predictions = model(inputs).argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    assert total == TEST_SAMPLES

    accuracy = correct / total

    results = {
        "model": "TeacherCNN",
        "dataset": "Fashion-MNIST",
        "precision": "FP32",
        "seed": SEED,
        "test_samples": total,
        "correct_predictions": correct,
        "incorrect_predictions": total - correct,
        "lab8_accuracy": LAB8_ACCURACY,
        "regression_threshold": THRESHOLD,
        "measured_accuracy": accuracy,
        "accuracy_difference": accuracy - LAB8_ACCURACY,
        "passed": accuracy >= THRESHOLD
    }

    results_dir = BASE_DIR / "results"
    results_dir.mkdir(exist_ok=True)

    (results_dir / "regression_results.json").write_text(
        json.dumps(results, indent=4)
    )

    (results_dir / "regression_test_indices.json").write_text(
        json.dumps(indices)
    )

    print("\nACCURACY REGRESSION RESULTS")
    print(json.dumps(results, indent=4))

    assert accuracy >= THRESHOLD, (
        f"Accuracy {accuracy:.4f} is below "
        f"threshold {THRESHOLD:.4f}"
    )
