from pathlib import Path
import json
import torch
import torch.nn as nn

from torchvision.models import (
    mobilenet_v3_small,
    MobileNet_V3_Small_Weights
)

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"

NUM_CLASSES = 25
IMAGE_SIZE = 224


def build_model(
    num_classes=NUM_CLASSES,
    pretrained=False
):

    weights = (
        MobileNet_V3_Small_Weights.IMAGENET1K_V1
        if pretrained
        else None
    )

    model = mobilenet_v3_small(weights=weights)

    input_features = model.classifier[-1].in_features

    model.classifier[-1] = nn.Linear(
        input_features,
        num_classes
    )

    return model


def count_parameters(model):

    total = sum(
        p.numel() for p in model.parameters()
    )

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    return total, trainable


def get_device():

    if torch.backends.mps.is_available():
        return torch.device("mps")

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


if __name__ == "__main__":

    torch.manual_seed(42)

    print("Creating MobileNetV3-Small model...")

    model = build_model(pretrained=True)

    total_params, trainable_params = count_parameters(
        model
    )

    device = get_device()

    model = model.to(device)
    model.eval()

    sample = torch.randn(
        1, 3, IMAGE_SIZE, IMAGE_SIZE
    ).to(device)

    with torch.inference_mode():
        output = model(sample)

    assert output.shape == (1, NUM_CLASSES)
    assert torch.isfinite(output).all()

    fp32_parameter_size_mb = (
        total_params * 4 / 1_000_000
    )

    information = {
        "architecture": "MobileNetV3-Small",
        "pretrained_weights": "IMAGENET1K_V1",
        "transfer_learning": True,
        "number_of_classes": NUM_CLASSES,
        "image_size": IMAGE_SIZE,
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "estimated_fp32_parameter_size_mb":
            fp32_parameter_size_mb,
        "device": str(device),
        "input_shape": list(sample.shape),
        "output_shape": list(output.shape)
    }

    RESULTS_DIR.mkdir(exist_ok=True)

    with open(
        RESULTS_DIR / "model_info.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(information, file, indent=4)

    print("\n========== MODEL INFORMATION ==========")
    print(json.dumps(information, indent=4))

    print("\nModel architecture test passed.")
    print("Model information saved.")
    print("Model ready for training.")