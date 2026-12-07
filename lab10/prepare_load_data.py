import json
from pathlib import Path
import torch
from torchvision import datasets, transforms

BASE_DIR = Path(__file__).resolve().parent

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

generator = torch.Generator().manual_seed(42)

indices = torch.randperm(
    len(dataset),
    generator=generator
)[:100].tolist()

payloads = []

for index in indices:
    image, label = dataset[index]

    payloads.append({
        "image": image.squeeze(0).tolist()
    })

output = BASE_DIR / "data/load_payloads.json"

output.write_text(json.dumps(payloads))

print("Load test images:", len(payloads))
print("Saved to:", output)
print("Load test data prepared successfully.")
