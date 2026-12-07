import json
from pathlib import Path

import torch
import numpy as np
from torchvision import datasets, transforms

BASE_DIR = Path(__file__).resolve().parent

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

dataset = datasets.FashionMNIST(
    root=str(BASE_DIR / "data"),
    train=True,
    download=True,
    transform=transform
)

generator = torch.Generator().manual_seed(42)

indices = torch.randperm(
    len(dataset),
    generator=generator
)[:1000].tolist()

means = []

for index in indices:
    image, _ = dataset[index]
    means.append(float(image.mean()))

reference = {
    "dataset": "Fashion-MNIST",
    "split": "train",
    "seed": 42,
    "samples": len(means),
    "feature": "normalized_mean_pixel_intensity",
    "mean": float(np.mean(means)),
    "std": float(np.std(means)),
    "values": means,
    "indices": indices
}

path = BASE_DIR / "results/reference_distribution.json"

path.write_text(json.dumps(reference, indent=4))

print("Reference distribution created.")
print("Training samples:", len(means))
print("Reference mean:", reference["mean"])
print("Reference std:", reference["std"])
print("Saved to:", path)
