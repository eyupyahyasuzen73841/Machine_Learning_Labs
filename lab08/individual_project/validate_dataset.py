from pathlib import Path
from collections import Counter, defaultdict
from datasets import load_from_disk
from tqdm import tqdm
import hashlib
import json
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "turkishfoods25"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)

dataset = load_from_disk(str(DATA_DIR))
class_names = dataset["train"].features["label"].names

distribution = {}
invalid_images = []
image_hashes = defaultdict(list)

print("Starting dataset validation...")

for split_name, split_data in dataset.items():

    assert split_data.features["label"].names == class_names

    counts = Counter()

    print(f"\nChecking {split_name} split...")

    for index in tqdm(range(len(split_data))):

        try:
            sample = split_data[index]
            image = sample["image"].convert("RGB")
            label = int(sample["label"])

            if not 0 <= label < len(class_names):
                raise ValueError("Invalid class label")

            if image.width <= 0 or image.height <= 0:
                raise ValueError("Invalid image dimensions")

            image_hash = hashlib.sha256(
                str(image.size).encode() + image.tobytes()
            ).hexdigest()

            image_hashes[image_hash].append({
                "split": split_name,
                "index": index,
                "label": label
            })

            counts[class_names[label]] += 1

        except Exception as error:
            invalid_images.append({
                "split": split_name,
                "index": index,
                "error": str(error)
            })

    distribution[split_name] = counts

    print(f"Valid images: {sum(counts.values())}")

duplicate_groups = [
    records for records in image_hashes.values()
    if len(records) > 1
]

cross_split_duplicates = [
    records for records in duplicate_groups
    if len({record["split"] for record in records}) > 1
]

conflicting_labels = [
    records for records in duplicate_groups
    if len({record["label"] for record in records}) > 1
]

distribution_df = pd.DataFrame(
    distribution
).reindex(class_names).fillna(0).astype(int)

distribution_df.to_csv(
    RESULTS_DIR / "class_distribution.csv",
    index_label="food_class"
)

distribution_df.plot(
    kind="bar",
    figsize=(18, 7)
)

plt.title("TurkishFoods-25 Class Distribution")
plt.xlabel("Food Category")
plt.ylabel("Number of Images")
plt.xticks(rotation=60, ha="right")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "class_distribution.png",
    dpi=150
)

plt.close()

report = {
    "dataset": "TurkishFoods-25",
    "number_of_classes": len(class_names),
    "total_images": sum(len(s) for s in dataset.values()),
    "valid_images": int(distribution_df.sum().sum()),
    "invalid_images": len(invalid_images),
    "unique_images": len(image_hashes),
    "duplicate_groups": len(duplicate_groups),
    "cross_split_duplicate_groups": len(cross_split_duplicates),
    "conflicting_label_groups": len(conflicting_labels),
    "splits": {
        name: len(split)
        for name, split in dataset.items()
    }
}

with open(
    RESULTS_DIR / "data_validation.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(report, file, indent=4)

with open(
    RESULTS_DIR / "duplicate_details.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump({
        "duplicates": duplicate_groups,
        "cross_split_duplicates": cross_split_duplicates,
        "conflicting_labels": conflicting_labels,
        "invalid_images": invalid_images
    }, file, indent=4)

print("\n========== CLASS DISTRIBUTION ==========")
print(distribution_df.to_string())

print("\n========== VALIDATION RESULTS ==========")
print(json.dumps(report, indent=4))

print("\nDataset validation completed.")
print("Results saved successfully.")