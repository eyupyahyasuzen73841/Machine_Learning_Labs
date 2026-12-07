import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
RESULTS = BASE_DIR / "results"

reference = json.loads(
    (RESULTS / "reference_distribution.json").read_text()
)

simulation = json.loads(
    (RESULTS / "drift_simulation.json").read_text()
)

records = [
    json.loads(line)
    for line in (BASE_DIR / "logs/requests.jsonl").read_text().splitlines()
    if line.strip()
]

valid = [
    r for r in records
    if r["endpoint"] == "/predict"
    and r["status_code"] == 200
    and r["input_mean"] is not None
]

assert len(valid) >= 400

normal = [r["input_mean"] for r in valid[-400:-200]]
shifted = [r["input_mean"] for r in valid[-200:]]

assert np.isclose(
    np.mean(normal),
    simulation["normal_input"]["drift"]["recent_mean"]
)

assert np.isclose(
    np.mean(shifted),
    simulation["shifted_input"]["drift"]["recent_mean"]
)

# Graph 1: Input distribution

plt.figure(figsize=(10, 6))

bins = np.linspace(-1, 1, 35)

plt.hist(
    reference["values"],
    bins=bins,
    density=True,
    alpha=0.45,
    label="Training reference"
)

plt.hist(
    normal,
    bins=bins,
    density=True,
    alpha=0.45,
    label="Normal input"
)

plt.hist(
    shifted,
    bins=bins,
    density=True,
    alpha=0.45,
    label="Shifted input"
)

plt.xlabel("Normalized Mean Pixel Intensity")
plt.ylabel("Probability Density")
plt.title("Input Distribution and Data Drift")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig(RESULTS / "drift_distribution.png", dpi=200)
plt.close()

# Graph 2: Accuracy degradation

normal_acc = simulation["normal_input"]["metrics"]["accuracy"] * 100
shifted_acc = simulation["shifted_input"]["metrics"]["accuracy"] * 100

plt.figure(figsize=(8, 5))

bars = plt.bar(
    ["Normal Input", "Shifted Input"],
    [normal_acc, shifted_acc],
    color=["seagreen", "indianred"]
)

plt.bar_label(bars, fmt="%.2f%%", padding=4)
plt.ylim(0, 105)
plt.ylabel("Accuracy (%)")
plt.title("Impact of Data Drift on Model Accuracy")
plt.grid(axis="y", alpha=0.2)
plt.tight_layout()
plt.savefig(RESULTS / "drift_accuracy.png", dpi=200)
plt.close()

# Graph 3: KS statistic

plt.figure(figsize=(8, 5))

bars = plt.bar(
    ["Normal Input", "Shifted Input"],
    [
        simulation["normal_input"]["drift"]["ks_statistic"],
        simulation["shifted_input"]["drift"]["ks_statistic"]
    ],
    color=["seagreen", "indianred"]
)

plt.bar_label(bars, fmt="%.3f", padding=4)
plt.ylim(0, 1.05)
plt.ylabel("KS Statistic")
plt.title("Kolmogorov-Smirnov Drift Comparison")
plt.grid(axis="y", alpha=0.2)
plt.tight_layout()
plt.savefig(RESULTS / "drift_ks_comparison.png", dpi=200)
plt.close()

# Summary table

rows = []

for scenario in ["normal_input", "shifted_input"]:
    entry = simulation[scenario]

    rows.append({
        "scenario": scenario,
        "accuracy_percent": entry["metrics"]["accuracy"] * 100,
        "mean_confidence": entry["metrics"]["mean_confidence"],
        "input_mean": entry["drift"]["recent_mean"],
        "ks_statistic": entry["drift"]["ks_statistic"],
        "p_value": entry["drift"]["p_value"],
        "drift_detected": entry["drift"]["drift_detected"],
        "status": entry["drift"]["status"]
    })

df = pd.DataFrame(rows)

df.to_csv(
    RESULTS / "drift_summary.csv",
    index=False
)

print(df.to_string(index=False))
print("\nDrift analysis completed successfully.")
