import random
import time
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import (
    TeacherCNN,
    StudentCNN,
    count_parameters
)

from train import (
    load_config,
    set_seed,
    get_dataloaders,
    evaluate,
    benchmark_latency
)


def distillation_loss(
    student_logits,
    teacher_logits,
    labels,
    temperature,
    alpha
):

    hard_loss = F.cross_entropy(
        student_logits, labels
    )

    student_log_probs = F.log_softmax(
        student_logits / temperature,
        dim=1
    )

    teacher_log_probs = F.log_softmax(
        teacher_logits / temperature,
        dim=1
    )

    # KL(student || teacher), following the lab manual.
    soft_loss = (
        student_log_probs.exp()
        * (student_log_probs - teacher_log_probs)
    ).sum(dim=1).mean()

    loss = (
        alpha * hard_loss
        + (1 - alpha)
        * temperature ** 2
        * soft_loss
    )

    return loss, hard_loss, soft_loss


def train_student_epoch(
    student,
    teacher,
    loader,
    optimizer,
    device,
    temperature,
    alpha
):

    student.train()

    if teacher is not None:
        teacher.eval()

    total_loss = 0
    total_hard_loss = 0
    total_soft_loss = 0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        student_logits = student(images)

        if teacher is not None:

            with torch.no_grad():
                teacher_logits = teacher(images)

            loss, hard_loss, soft_loss = (
                distillation_loss(
                    student_logits,
                    teacher_logits,
                    labels,
                    temperature,
                    alpha
                )
            )

        else:

            hard_loss = F.cross_entropy(
                student_logits, labels
            )

            soft_loss = torch.zeros(
                (), device=device
            )

            loss = hard_loss

        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size
        total_hard_loss += (
            hard_loss.item() * batch_size
        )
        total_soft_loss += (
            soft_loss.item() * batch_size
        )

        correct += (
            student_logits.argmax(1) == labels
        ).sum().item()

        total += batch_size

    return {
        "train_loss": total_loss / total,
        "train_hard_loss": total_hard_loss / total,
        "train_soft_loss": total_soft_loss / total,
        "train_accuracy": correct / total
    }


def run_experiment(config, method):

    set_seed(config["project"]["seed"])

    device = torch.device(
        config["training"]["device"]
    )

    checkpoints_dir = Path(
        config["paths"]["checkpoints"]
    )

    results_dir = Path(
        config["paths"]["results"]
    )

    train_loader, test_loader = get_dataloaders(
        config
    )

    student = StudentCNN(
        num_classes=config["model"]["num_classes"]
    ).to(device)

    teacher = None

    temperature = config["distillation"]["temperature"]
    alpha = config["distillation"]["alpha"]

    if method == "distilled":

        teacher = TeacherCNN(
            num_classes=config["model"]["num_classes"]
        ).to(device)

        teacher.load_state_dict(
            torch.load(
                checkpoints_dir / "teacher_baseline.pt",
                map_location=device,
                weights_only=True
            )
        )

        teacher.eval()

        for parameter in teacher.parameters():
            parameter.requires_grad_(False)

    optimizer = torch.optim.Adam(
        student.parameters(),
        lr=config["training"]["learning_rate"]
    )

    criterion = nn.CrossEntropyLoss()

    epochs = config["training"]["student_epochs"]

    history = []

    print(
        f"\nTraining {method} student...",
        flush=True
    )

    print("Parameters:", count_parameters(student))

    start_time = time.perf_counter()

    for epoch in range(1, epochs + 1):

        epoch_start = time.perf_counter()

        metrics = train_student_epoch(
            student,
            teacher,
            train_loader,
            optimizer,
            device,
            temperature,
            alpha
        )

        test_loss, test_accuracy = evaluate(
            student,
            test_loader,
            criterion,
            device
        )

        epoch_time = time.perf_counter() - epoch_start

        history.append({
            "method": method,
            "epoch": epoch,
            **metrics,
            "test_loss": test_loss,
            "test_accuracy": test_accuracy,
            "epoch_time_seconds": epoch_time
        })

        print(
            f"Epoch {epoch}/{epochs} | "
            f"Train Accuracy: "
            f"{metrics['train_accuracy']:.4f} | "
            f"Test Accuracy: {test_accuracy:.4f} | "
            f"Test Loss: {test_loss:.4f} | "
            f"Time: {epoch_time:.2f}s",
            flush=True
        )

    training_time = time.perf_counter() - start_time

    model_path = (
        checkpoints_dir / f"student_{method}.pt"
    )

    torch.save(
        student.state_dict(),
        model_path
    )

    size_bytes = model_path.stat().st_size

    pd.DataFrame(history).to_csv(
        results_dir / f"task4_{method}_history.csv",
        index=False
    )

    summary = {
        "model": f"student_{method}",
        "method": method,
        "parameters": count_parameters(student),
        "epochs": epochs,
        "temperature": (
            temperature if teacher is not None else None
        ),
        "alpha": (
            alpha if teacher is not None else None
        ),
        "final_train_accuracy": (
            metrics["train_accuracy"]
        ),
        "final_test_accuracy": test_accuracy,
        "final_test_loss": test_loss,
        "model_size_bytes": size_bytes,
        "model_size_mib": (
            size_bytes / (1024 ** 2)
        ),
        "training_time_seconds": training_time
    }

    return student.cpu().eval(), summary, history


def save_plots(results, history, results_dir):

    plt.figure(figsize=(9, 6))

    for method in ["plain", "distilled"]:

        subset = history[
            history["method"] == method
        ]

        plt.plot(
            subset["epoch"],
            subset["test_accuracy"] * 100,
            marker="o",
            label=method.capitalize()
        )

    plt.xlabel("Epoch")
    plt.ylabel("Test Accuracy (%)")
    plt.title("Plain vs Distilled Student Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        results_dir / "task4_student_accuracy.png",
        dpi=200
    )

    plt.close()

    plt.figure(figsize=(9, 6))

    for method in ["plain", "distilled"]:

        subset = history[
            history["method"] == method
        ]

        plt.plot(
            subset["epoch"],
            subset["test_loss"],
            marker="o",
            label=method.capitalize()
        )

    plt.xlabel("Epoch")
    plt.ylabel("Test Cross-Entropy Loss")
    plt.title("Plain vs Distilled Student Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        results_dir / "task4_student_loss.png",
        dpi=200
    )

    plt.close()

    labels = [
        "Teacher",
        "Plain Student",
        "Distilled Student"
    ]

    plt.figure(figsize=(9, 6))

    plt.bar(
        labels,
        results["final_test_accuracy"] * 100
    )

    plt.ylabel("Test Accuracy (%)")
    plt.title("Teacher and Student Accuracy")
    plt.tight_layout()

    plt.savefig(
        results_dir / "task4_accuracy_comparison.png",
        dpi=200
    )

    plt.close()

    plt.figure(figsize=(9, 6))

    plt.bar(
        labels,
        results["model_size_mib"]
    )

    plt.ylabel("Model Size (MiB)")
    plt.title("Teacher and Student Model Size")
    plt.tight_layout()

    plt.savefig(
        results_dir / "task4_size_comparison.png",
        dpi=200
    )

    plt.close()

    plt.figure(figsize=(9, 6))

    plt.bar(
        labels,
        results["median_latency_ms"]
    )

    plt.ylabel("Median CPU Latency (ms)")
    plt.title("Teacher and Student Inference Latency")
    plt.tight_layout()

    plt.savefig(
        results_dir / "task4_latency_comparison.png",
        dpi=200
    )

    plt.close()


def main():

    config = load_config()

    results_dir = Path(
        config["paths"]["results"]
    )

    checkpoints_dir = Path(
        config["paths"]["checkpoints"]
    )

    print(
        "Starting knowledge distillation study...",
        flush=True
    )

    plain, plain_summary, plain_history = (
        run_experiment(config, "plain")
    )

    distilled, distilled_summary, distilled_history = (
        run_experiment(config, "distilled")
    )

    teacher = TeacherCNN(
        num_classes=config["model"]["num_classes"]
    )

    teacher.load_state_dict(
        torch.load(
            checkpoints_dir / "teacher_baseline.pt",
            map_location="cpu",
            weights_only=True
        )
    )

    teacher.eval()

    models = {
        "teacher_baseline": teacher,
        "student_plain": plain,
        "student_distilled": distilled
    }

    baseline = pd.read_csv(
        results_dir / "task1_teacher_summary.csv"
    ).iloc[0].to_dict()

    baseline["model"] = "teacher_baseline"
    baseline["method"] = "teacher"

    summaries = pd.DataFrame([
        baseline,
        plain_summary,
        distilled_summary
    ])

    # Benchmark all three models in the same session.
    benchmark_records = []

    for round_number in range(1, 4):

        names = list(models.keys())

        random.Random(
            config["project"]["seed"] + round_number
        ).shuffle(names)

        print(
            f"\nBenchmark round {round_number}/3",
            flush=True
        )

        for name in names:

            set_seed(config["project"]["seed"])

            latency = benchmark_latency(
                models[name], config
            )

            benchmark_records.append({
                "model": name,
                "round": round_number,
                **latency
            })

            print(
                f"{name}: "
                f"{latency['median_latency_ms']:.4f} ms",
                flush=True
            )

    benchmarks = pd.DataFrame(benchmark_records)

    benchmarks.to_csv(
        results_dir / "task4_benchmark_rounds.csv",
        index=False
    )

    aggregated = benchmarks.groupby(
        "model", as_index=False
    ).agg(
        mean_latency_ms=("mean_latency_ms", "mean"),
        median_latency_ms=("median_latency_ms", "median"),
        p95_latency_ms=("p95_latency_ms", "mean"),
        round_median_std_ms=("median_latency_ms", "std")
    )

    summaries = summaries.drop(
        columns=[
            "mean_latency_ms",
            "median_latency_ms",
            "p95_latency_ms"
        ],
        errors="ignore"
    )

    results = summaries.merge(
        aggregated,
        on="model",
        sort=False
    )

    teacher_latency = results.loc[
        results["method"] == "teacher",
        "median_latency_ms"
    ].iloc[0]

    teacher_parameters = count_parameters(teacher)

    results["speedup_vs_teacher"] = (
        teacher_latency
        / results["median_latency_ms"]
    )

    results["parameter_reduction"] = (
        1 - results["parameters"]
        / teacher_parameters
    )

    history = pd.DataFrame(
        plain_history + distilled_history
    )

    history.to_csv(
        results_dir / "task4_student_history.csv",
        index=False
    )

    results.to_csv(
        results_dir / "task4_distillation_results.csv",
        index=False
    )

    save_plots(
        results,
        history,
        results_dir
    )

    accuracy_gain = (
        distilled_summary["final_test_accuracy"]
        - plain_summary["final_test_accuracy"]
    )

    print("\nKnowledge Distillation Results:")

    print(
        results[[
            "model",
            "parameters",
            "final_test_accuracy",
            "model_size_mib",
            "median_latency_ms",
            "speedup_vs_teacher",
            "training_time_seconds"
        ]].to_string(index=False)
    )

    print(
        f"\nDistillation accuracy gain: "
        f"{accuracy_gain * 100:+.2f} percentage points"
    )

    print(
        "\nKnowledge distillation study "
        "completed successfully."
    )


if __name__ == "__main__":
    main()