
import copy
import json
import random
import time
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, TensorDataset

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


SEED = 42
BATCH_SIZE = 64
MAX_EPOCHS = 100
LEARNING_RATE = 0.001
PATIENCE = 15

HIDDEN_LAYERS = [128, 64, 32]

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/processed"
CHECKPOINTS = ROOT / "checkpoints"
RESULTS = ROOT / "results"

CHECKPOINTS.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

MODEL_PATH = CHECKPOINTS / "fuel_baseline.pt"


class FuelConsumptionMLP(nn.Module):

    def __init__(self, input_size):

        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):

        return self.network(x).squeeze(-1)


def set_seed():

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    torch.use_deterministic_algorithms(True)


def load_split(name):

    with np.load(DATA / f"{name}.npz") as data:

        X = torch.from_numpy(
            data["X"].astype(np.float32)
        )

        y = torch.from_numpy(
            data["y"].astype(np.float32)
        )

    return X, y


@torch.inference_mode()
def predict(model, inputs):

    model.eval()

    predictions = []

    for batch in inputs.split(256):

        predictions.append(
            model(batch).cpu()
        )

    return torch.cat(
        predictions
    ).numpy()


def calculate_metrics(targets, predictions):

    mse = mean_squared_error(
        targets,
        predictions
    )

    return {
        "mae": float(
            mean_absolute_error(
                targets,
                predictions
            )
        ),
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "r2": float(
            r2_score(
                targets,
                predictions
            )
        )
    }


@torch.inference_mode()
def benchmark(model, sample):

    model.eval()

    rounds = []

    for round_number in range(1, 4):

        for _ in range(50):
            model(sample)

        timings = []

        for _ in range(300):

            start = time.perf_counter()

            model(sample)

            elapsed = (
                time.perf_counter() - start
            ) * 1000

            timings.append(elapsed)

        rounds.append({
            "round": round_number,
            "mean_latency_ms": float(
                np.mean(timings)
            ),
            "median_latency_ms": float(
                np.median(timings)
            ),
            "p95_latency_ms": float(
                np.percentile(timings, 95)
            )
        })

    df = pd.DataFrame(rounds)

    df.to_csv(
        RESULTS / "baseline_benchmark.csv",
        index=False
    )

    return {
        "mean_latency_ms": float(
            df["mean_latency_ms"].mean()
        ),
        "median_latency_ms": float(
            df["median_latency_ms"].median()
        ),
        "p95_latency_ms": float(
            df["p95_latency_ms"].mean()
        )
    }


def main():

    set_seed()

    torch.set_num_threads(1)

    print("Starting fuel consumption baseline training...")

    X_train, y_train = load_split("train")
    X_val, y_val = load_split("validation")
    X_test, y_test = load_split("test")

    input_size = X_train.shape[1]

    print(f"Input features: {input_size}")
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Test samples: {len(X_test)}")

    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=generator
    )

    model = FuelConsumptionMLP(
        input_size
    ).cpu()

    print("\nModel architecture:")
    print(model)

    parameter_count = sum(
        p.numel()
        for p in model.parameters()
    )

    print(f"Parameters: {parameter_count}")

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_validation_loss = float("inf")
    best_state = None
    best_epoch = 0
    epochs_without_improvement = 0

    history = []

    training_start = time.perf_counter()

    for epoch in range(1, MAX_EPOCHS + 1):

        model.train()

        loss_sum = 0.0
        samples_seen = 0

        for inputs, targets in train_loader:

            optimizer.zero_grad(
                set_to_none=True
            )

            predictions = model(inputs)

            loss = criterion(
                predictions,
                targets
            )

            loss.backward()
            optimizer.step()

            loss_sum += (
                loss.item() * len(inputs)
            )

            samples_seen += len(inputs)

        train_loss = (
            loss_sum / samples_seen
        )

        validation_predictions = predict(
            model,
            X_val
        )

        validation_metrics = calculate_metrics(
            y_val.numpy(),
            validation_predictions
        )

        validation_loss = (
            validation_metrics["mse"]
        )

        if not np.isfinite(validation_loss):
            raise RuntimeError(
                "Non-finite validation loss."
            )

        history.append({
            "epoch": epoch,
            "train_mse": train_loss,
            "validation_mse": validation_loss,
            "validation_mae": validation_metrics["mae"],
            "validation_rmse": validation_metrics["rmse"],
            "validation_r2": validation_metrics["r2"]
        })

        print(
            f"Epoch {epoch:03d}/{MAX_EPOCHS} | "
            f"Train MSE: {train_loss:.6f} | "
            f"Val MSE: {validation_loss:.6f} | "
            f"Val MAE: {validation_metrics['mae']:.4f} | "
            f"Val R2: {validation_metrics['r2']:.4f}"
        )

        if validation_loss < best_validation_loss:

            best_validation_loss = (
                validation_loss
            )

            best_state = copy.deepcopy(
                model.state_dict()
            )

            best_epoch = epoch

            epochs_without_improvement = 0

        else:

            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:

            print(
                f"\nEarly stopping at epoch {epoch}."
            )

            break

    training_time = (
        time.perf_counter() - training_start
    )

    model.load_state_dict(best_state)
    model.eval()

    print(f"\nBest epoch: {best_epoch}")

    history_df = pd.DataFrame(history)

    history_df.to_csv(
        RESULTS / "training_history.csv",
        index=False
    )

    # Save the best validation checkpoint.
    torch.save({
        "state_dict": model.state_dict(),
        "input_size": input_size,
        "hidden_layers": HIDDEN_LAYERS,
        "best_epoch": best_epoch,
        "seed": SEED
    }, MODEL_PATH)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    restored = FuelConsumptionMLP(
        checkpoint["input_size"]
    )

    restored.load_state_dict(
        checkpoint["state_dict"]
    )

    restored.eval()

    with torch.inference_mode():

        torch.testing.assert_close(
            model(X_val[:16]),
            restored(X_val[:16]),
            rtol=0,
            atol=0
        )

    print("Checkpoint reload validation passed.")

    train_predictions = predict(
        model,
        X_train
    )

    validation_predictions = predict(
        model,
        X_val
    )

    # Test set is evaluated after model selection.
    test_predictions = predict(
        model,
        X_test
    )

    train_metrics = calculate_metrics(
        y_train.numpy(),
        train_predictions
    )

    validation_metrics = calculate_metrics(
        y_val.numpy(),
        validation_predictions
    )

    test_metrics = calculate_metrics(
        y_test.numpy(),
        test_predictions
    )

    # Naive reference: training target mean.
    naive_predictions = np.full(
        len(y_test),
        float(y_train.mean()),
        dtype=np.float32
    )

    naive_metrics = calculate_metrics(
        y_test.numpy(),
        naive_predictions
    )

    latency = benchmark(
        model,
        X_test[:1]
    )

    size_bytes = MODEL_PATH.stat().st_size

    metrics = {
        "project": "AI-Based Vehicle Fuel Consumption Prediction",
        "student_id": "73841",
        "model": "MLP Regression",
        "precision": "FP32",
        "target_unit": "L/100 km",
        "seed": SEED,
        "device": "CPU",
        "cpu_threads": torch.get_num_threads(),
        "platform": platform.platform(),
        "pytorch_version": str(torch.__version__),
        "input_features": input_size,
        "hidden_layers": HIDDEN_LAYERS,
        "parameters": parameter_count,
        "optimizer": "Adam",
        "loss_function": "MSE",
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "early_stopping_patience": PATIENCE,
        "training_time_seconds": training_time,
        "train_samples": len(X_train),
        "validation_samples": len(X_val),
        "test_samples": len(X_test),
        "train_metrics": train_metrics,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "naive_mean_baseline_test_metrics": naive_metrics,
        "model_size_bytes": size_bytes,
        "model_size_mb": size_bytes / 1000000,
        "model_size_mib": size_bytes / (1024 ** 2),
        "latency": latency,
        "latency_scope": "Model-only CPU inference, batch size 1",
        "checkpoint_reload_passed": True,
        "success_targets": {
            "mae_max": 1.0,
            "r2_min": 0.90,
            "model_size_mb_max": 5.0,
            "median_latency_ms_max": 50.0
        },
        "targets_achieved": {
            "mae": test_metrics["mae"] <= 1.0,
            "r2": test_metrics["r2"] >= 0.90,
            "model_size": size_bytes <= 5000000,
            "model_only_latency": (
                latency["median_latency_ms"] <= 50.0
            )
        }
    }

    with open(
        ROOT / "metrics.json",
        "w"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4,
            allow_nan=False
        )

    split_indices = pd.read_csv(
        DATA / "split_indices.csv"
    )

    test_indices = split_indices.loc[
        split_indices["split"] == "test",
        "row_index"
    ].to_numpy()

    prediction_df = pd.DataFrame({
        "row_index": test_indices,
        "actual_fuel_consumption": y_test.numpy(),
        "predicted_fuel_consumption": test_predictions,
        "absolute_error": np.abs(
            y_test.numpy() - test_predictions
        ),
        "residual": (
            y_test.numpy() - test_predictions
        )
    })

    prediction_df.to_csv(
        RESULTS / "test_predictions.csv",
        index=False
    )

    # Learning curves.
    plt.figure(figsize=(10, 6))

    plt.plot(
        history_df["epoch"],
        history_df["train_mse"],
        label="Training MSE"
    )

    plt.plot(
        history_df["epoch"],
        history_df["validation_mse"],
        label="Validation MSE"
    )

    plt.axvline(
        best_epoch,
        color="gray",
        linestyle="--",
        label="Best epoch"
    )

    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.title("Fuel Consumption MLP Learning Curves")
    plt.yscale("log")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS / "training_loss.png",
        dpi=200
    )

    plt.close()

    # Actual versus predicted values.
    plt.figure(figsize=(8, 7))

    plt.scatter(
        y_test.numpy(),
        test_predictions,
        alpha=0.4,
        s=15
    )

    minimum = min(
        float(y_test.min()),
        float(test_predictions.min())
    )

    maximum = max(
        float(y_test.max()),
        float(test_predictions.max())
    )

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--",
        color="red",
        label="Perfect prediction"
    )

    plt.xlabel("Actual Consumption (L/100 km)")
    plt.ylabel("Predicted Consumption (L/100 km)")
    plt.title("Actual vs Predicted Fuel Consumption")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS / "actual_vs_predicted.png",
        dpi=200
    )

    plt.close()

    # Residual distribution.
    plt.figure(figsize=(9, 5))

    plt.hist(
        prediction_df["residual"],
        bins=40,
        edgecolor="black"
    )

    plt.axvline(
        0,
        color="red",
        linestyle="--"
    )

    plt.xlabel("Residual (L/100 km)")
    plt.ylabel("Frequency")
    plt.title("Test Prediction Residuals")
    plt.tight_layout()

    plt.savefig(
        RESULTS / "residual_distribution.png",
        dpi=200
    )

    plt.close()

    print("\nFinal Baseline Metrics:")

    print(
        json.dumps(
            metrics,
            indent=4
        )
    )

    print(
        "\nIndividual project baseline "
        "training completed successfully."
    )


if __name__ == "__main__":
    main()
