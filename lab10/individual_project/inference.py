import json
from pathlib import Path
from time import perf_counter

import torch
from PIL import Image
from torchvision import transforms

from food_model import build_model

BASE_DIR = Path(__file__).resolve().parent

CHECKPOINT = BASE_DIR / "checkpoints/food_baseline.pt"

CONFIG = json.loads(
    (BASE_DIR / "preprocessing_config.json").read_text()
)

METRICS = json.loads(
    (BASE_DIR / "metrics.json").read_text()
)

CLASSES = CONFIG["classes"]

assert len(CLASSES) == 25
assert len(set(CLASSES)) == 25

torch.set_num_threads(4)

TRANSFORM = transforms.Compose([
    transforms.Resize(CONFIG["evaluation_resize"]),
    transforms.CenterCrop(CONFIG["image_size"]),
    transforms.ToTensor(),
    transforms.Normalize(
        CONFIG["mean"],
        CONFIG["std"]
    )
])


def load_model():

    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )

    for key in ["classes", "class_names"]:
        if key in checkpoint:
            assert list(checkpoint[key]) == CLASSES

    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    model = build_model(
        num_classes=len(CLASSES),
        pretrained=False
    )

    model.load_state_dict(
        state_dict,
        strict=True
    )

    model.eval()

    return model


def predict_image(model, image):

    tensor = TRANSFORM(
        image.convert("RGB")
    ).unsqueeze(0)

    start = perf_counter()

    with torch.inference_mode():

        logits = model(tensor)

        probabilities = torch.softmax(
            logits, dim=1
        )[0]

        values, indices = probabilities.topk(3)

    latency_ms = (perf_counter() - start) * 1000

    predictions = []

    for score, index in zip(values, indices):

        predictions.append({
            "class_id": int(index),
            "food_name": CLASSES[int(index)],
            "confidence": float(score)
        })

    return {
        "prediction": predictions[0]["food_name"],
        "confidence": predictions[0]["confidence"],
        "top3": predictions,
        "probabilities": probabilities.tolist(),
        "inference_latency_ms": round(latency_ms, 4)
    }


if __name__ == "__main__":

    model = load_model()

    print("Model loaded successfully.")
    print("Architecture: MobileNetV3-Small")
    print("Device: CPU")
    print("Number of classes:", len(CLASSES))

    print("\nSupported Turkish foods:")

    for index, name in enumerate(CLASSES):
        print(f"{index}: {name}")

    sample = Image.new("RGB", (256, 256))

    result = predict_image(model, sample)

    assert len(result["probabilities"]) == 25

    assert abs(
        sum(result["probabilities"]) - 1
    ) < 1e-5

    assert len(result["top3"]) == 3

    print("\nOutput shape: 25 probabilities")
    print("Probability validation: PASSED")
    print("Top-3 validation: PASSED")
    print("Inference smoke test: PASSED")
