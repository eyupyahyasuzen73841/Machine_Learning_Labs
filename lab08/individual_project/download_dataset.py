from pathlib import Path
from datasets import load_dataset
import json

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"

DATA_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

DATASET_NAME = "yunusserhat/TurkishFoods-25"

print("Downloading TurkishFoods-25 dataset...")

dataset = load_dataset(DATASET_NAME)

print("\nDataset downloaded successfully.")
print(dataset)

class_names = dataset["train"].features["label"].names

print("\n========== DATASET INFORMATION ==========")

print(f"Number of classes: {len(class_names)}")

total_images = 0

for split_name, split_data in dataset.items():
    print(f"{split_name}: {len(split_data)} images")
    total_images += len(split_data)

print(f"\nTotal images: {total_images}")

print("\n========== FOOD CLASSES ==========")

for index, name in enumerate(class_names):
    print(f"{index}: {name}")

print("\nSaving dataset locally...")

dataset.save_to_disk(
    str(DATA_DIR / "turkishfoods25")
)

metadata = {
    "dataset_name": DATASET_NAME,
    "total_images": total_images,
    "number_of_classes": len(class_names),
    "classes": class_names,
    "splits": {
        name: len(split)
        for name, split in dataset.items()
    }
}

with open(
    RESULTS_DIR / "dataset_info.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(metadata, file, indent=4, ensure_ascii=False)

print("\nDataset and metadata saved successfully.")
print("Download completed.")