from pathlib import Path
import json
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from datasets import load_from_disk

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "turkishfoods25_clean"
RESULTS_DIR = BASE_DIR / "results"

IMAGE_SIZE = 224
BATCH_SIZE = 32
SEED = 42

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def get_transforms():

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(
            IMAGE_SIZE,
            scale=(0.75, 1.0)
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(
            brightness=0.15,
            contrast=0.15,
            saturation=0.15
        ),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)
    ])

    eval_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)
    ])

    return train_transform, eval_transform


class TurkishFoodDataset(Dataset):

    def __init__(self, dataset, transform):

        self.dataset = dataset
        self.transform = transform

    def __len__(self):

        return len(self.dataset)

    def __getitem__(self, index):

        sample = self.dataset[index]

        image = sample["image"].convert("RGB")
        label = int(sample["label"])

        image = self.transform(image)

        return image, label


def get_dataloaders(batch_size=BATCH_SIZE):

    dataset = load_from_disk(str(DATA_DIR))

    class_names = dataset["train"].features["label"].names

    train_transform, eval_transform = get_transforms()

    train_dataset = TurkishFoodDataset(
        dataset["train"],
        train_transform
    )

    validation_dataset = TurkishFoodDataset(
        dataset["eval"],
        eval_transform
    )

    test_dataset = TurkishFoodDataset(
        dataset["test"],
        eval_transform
    )

    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=generator
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    return (
        train_loader,
        validation_loader,
        test_loader,
        class_names
    )


if __name__ == "__main__":

    torch.manual_seed(SEED)

    train_loader, val_loader, test_loader, classes = (
        get_dataloaders()
    )

    images, labels = next(iter(train_loader))

    assert images.shape == (32, 3, 224, 224)
    assert torch.isfinite(images).all()
    assert labels.min().item() >= 0
    assert labels.max().item() < len(classes)

    print("========== DATA PIPELINE ==========")

    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")

    print(f"Number of classes: {len(classes)}")
    print(f"Image shape: {images.shape}")
    print(f"Label shape: {labels.shape}")
    print(f"Image dtype: {images.dtype}")
    print(f"Batch size: {BATCH_SIZE}")

    print(f"Training batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")

    print(f"MPS available: {torch.backends.mps.is_available()}")

    config = {
        "image_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "seed": SEED,
        "mean": MEAN,
        "std": STD,
        "classes": classes,
        "training_samples": len(train_loader.dataset),
        "validation_samples": len(val_loader.dataset),
        "test_samples": len(test_loader.dataset),
        "evaluation_resize": 256,
        "evaluation_center_crop": IMAGE_SIZE,
        "augmentation": "training only",
        "num_workers": 0
    }

    RESULTS_DIR.mkdir(exist_ok=True)

    with open(
        RESULTS_DIR / "preprocessing_config.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(config, file, indent=4)

    print("\nData pipeline test passed.")
    print("Preprocessing configuration saved.")