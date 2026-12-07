from pathlib import Path
import json
import torch
from model import TeacherCNN

BASE_DIR = Path(__file__).resolve().parent

torch.manual_seed(42)
torch.set_num_threads(1)

lab8_path = BASE_DIR / "checkpoints/baseline_fp32.pt"
lab9_path = BASE_DIR.parent / "lab09/checkpoints/teacher_baseline.pt"

def load_weights(path):
    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    for key in ["model_state_dict", "state_dict"]:
        if key in checkpoint:
            return checkpoint[key]

    return checkpoint

weights8 = load_weights(lab8_path)
weights9 = load_weights(lab9_path)

same_keys = set(weights8.keys()) == set(weights9.keys())

same_weights = same_keys and all(
    torch.equal(weights8[key], weights9[key])
    for key in weights8
)

model8 = TeacherCNN()
model9 = TeacherCNN()

model8.load_state_dict(weights8)
model9.load_state_dict(weights9)

model8.eval()
model9.eval()

sample = torch.rand(1, 1, 28, 28) * 2 - 1

with torch.inference_mode():
    output8 = model8(sample)
    output9 = model9(sample)

    probabilities = torch.softmax(output8, dim=1)

results = {
    "architecture": "TeacherCNN",
    "precision": "FP32",
    "parameters": sum(p.numel() for p in model8.parameters()),
    "same_checkpoint_keys": same_keys,
    "identical_model_weights": same_weights,
    "maximum_output_difference": float(
        (output8 - output9).abs().max()
    ),
    "input_shape": list(sample.shape),
    "output_shape": list(output8.shape),
    "probabilities_sum": float(probabilities.sum()),
    "predicted_class": int(probabilities.argmax()),
    "confidence": float(probabilities.max()),
    "lab8_accuracy": 0.924,
    "regression_threshold": 0.904,
    "cpu_threads": 1
}

output_path = BASE_DIR / "results/model_verification.json"
output_path.parent.mkdir(exist_ok=True)

output_path.write_text(
    json.dumps(results, indent=4),
    encoding="utf-8"
)

print(json.dumps(results, indent=4))
print("\nModel verification completed.")
