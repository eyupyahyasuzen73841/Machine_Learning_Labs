from pathlib import Path
from datasets import load_from_disk, DatasetDict
from collections import Counter
import json
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"

dataset = load_from_disk(
    str(DATA_DIR / "turkishfoods25")
)

class_names = dataset["train"].features["label"].names

with open(
    RESULTS_DIR / "duplicate_details.json",
    encoding="utf-8"
) as file:
    details = json.load(file)

remove_indices = {
    name: set() for name in dataset
}

# Remove invalid images
for record in details["invalid_images"]:
    remove_indices[record["split"]].add(
        record["index"]
    )

# Preserve test images before validation
# and training images when removing duplicates
priority = {
    "test": 0,
    "eval": 1,
    "train": 2
}

for group in details["duplicates"]:

    labels = {
        record["label"] for record in group
    }

    # Remove all copies with conflicting labels
    if len(labels) > 1:
        for record in group:
            remove_indices[record["split"]].add(
                record["index"]
            )
        continue

    # Keep one copy of each unique image
    ordered = sorted(
        group,
        key=lambda record: (
            priority[record["split"]],
            record["index"]
        )
    )

    for record in ordered[1:]:
        remove_indices[record["split"]].add(
            record["index"]
        )

clean_dataset = DatasetDict()
summary = {}
distribution = {}

print("Cleaning TurkishFoods-25 dataset...")

for name, split in dataset.items():

    keep_indices = [
        index for index in range(len(split))
        if index not in remove_indices[name]
    ]

    clean_split = split.select(keep_indices)

    clean_dataset[name] = clean_split

    counts = Counter(clean_split["label"])

    distribution[name] = {
        class_names[index]: counts.get(index, 0)
        for index in range(len(class_names))
    }

    assert len(counts) == len(class_names), (
        f"Missing classes in {name}"
    )

    summary[name] = {
        "original_images": len(split),
        "removed_images": len(remove_indices[name]),
        "clean_images": len(clean_split)
    }

    print(f"\n{name.upper()}")
    print(f"Original: {len(split)}")
    print(f"Removed: {len(remove_indices[name])}")
    print(f"Remaining: {len(clean_split)}")

# Verify that every duplicate group
# contains at most one retained image
for group in details["duplicates"]:

    remaining = [
        record for record in group
        if record["index"] not in
        remove_indices[record["split"]]
    ]

    assert len(remaining) <= 1

    if len({r["label"] for r in group}) > 1:
        assert len(remaining) == 0

output_path = DATA_DIR / "turkishfoods25_clean"

clean_dataset.save_to_disk(str(output_path))

original_total = sum(
    len(split) for split in dataset.values()
)

clean_total = sum(
    len(split) for split in clean_dataset.values()
)

report = {
    "dataset": "TurkishFoods-25",
    "original_total": original_total,
    "clean_total": clean_total,
    "removed_total": original_total - clean_total,
    "number_of_classes": len(class_names),
    "splits": summary,
    "duplicate_policy": "test > eval > train",
    "conflicting_labels": "all copies removed",
    "exact_duplicate_check": "passed"
}

with open(
    RESULTS_DIR / "cleaning_report.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(report, file, indent=4)

with open(
    RESULTS_DIR / "removed_indices.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(
        {
            name: sorted(indices)
            for name, indices in remove_indices.items()
        },
        file,
        indent=4
    )

pd.DataFrame(distribution).to_csv(
    RESULTS_DIR / "clean_class_distribution.csv",
    index_label="food_class"
)

print("\n========== CLEANING RESULTS ==========")
print(json.dumps(report, indent=4))

print("\nDataset cleaning completed.")
print("Original dataset preserved.")
print("Clean dataset saved successfully.")