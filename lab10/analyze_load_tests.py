import json
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
RESULTS = BASE_DIR / "results"

rows = []

for users in [1, 10, 50, 100]:
    df = pd.read_csv(
        RESULTS / f"locust_{users}_stats.csv"
    )

    row = df[df["Name"] == "Aggregated"].iloc[0]

    rows.append({
        "concurrent_users": users,
        "requests": int(row["Request Count"]),
        "failures": int(row["Failure Count"]),
        "mean_latency_ms": row["Average Response Time"],
        "p50_ms": row["50%"],
        "p95_ms": row["95%"],
        "p99_ms": row["99%"],
        "min_latency_ms": row["Min Response Time"],
        "max_latency_ms": row["Max Response Time"],
        "requests_per_second": row["Requests/s"],
        "failure_rate_percent": (
            row["Failure Count"] /
            row["Request Count"] * 100
        )
    })

summary = pd.DataFrame(rows)

summary.to_csv(
    RESULTS / "load_test_summary.csv",
    index=False
)

offline = json.loads(
    (BASE_DIR.parent /
     "lab09/results/task2_latency_summary.json").read_text()
)

comparison = [{
    "scenario": "Lab 9 Offline",
    "p50_ms": offline["p50_ms"],
    "p95_ms": offline["p95_ms"],
    "p99_ms": offline["p99_ms"]
}]

for row in rows:
    comparison.append({
        "scenario": f"Lab 10 - {row['concurrent_users']} users",
        "p50_ms": row["p50_ms"],
        "p95_ms": row["p95_ms"],
        "p99_ms": row["p99_ms"]
    })

comparison = pd.DataFrame(comparison)

comparison.to_csv(
    RESULTS / "offline_online_comparison.csv",
    index=False
)

labels = summary["concurrent_users"].astype(str)

# Graph 1: Throughput
plt.figure(figsize=(9, 5))
plt.bar(
    labels,
    summary["requests_per_second"],
    color="steelblue"
)
plt.xlabel("Concurrent Users")
plt.ylabel("Requests per Second")
plt.title("API Throughput under Increasing Load")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(
    RESULTS / "load_test_throughput.png",
    dpi=200
)
plt.close()

# Graph 2: Latency percentiles
plt.figure(figsize=(9, 5))

for metric in ["p50", "p95", "p99"]:
    plt.plot(
        labels,
        summary[f"{metric}_ms"],
        marker="o",
        label=metric
    )

plt.xlabel("Concurrent Users")
plt.ylabel("Latency (ms)")
plt.title("Online Latency Percentiles")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(
    RESULTS / "load_test_latency.png",
    dpi=200
)
plt.close()

# Graph 3: Offline vs Online
ax = comparison.set_index("scenario").plot(
    kind="bar",
    figsize=(12, 6),
    logy=True
)

ax.set_ylabel("Latency (ms, log scale)")
ax.set_xlabel("")
ax.set_title("Lab 9 Offline vs Lab 10 Online Latency")

plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.savefig(
    RESULTS / "offline_online_latency.png",
    dpi=200
)
plt.close()

# Summary
print("\nLOAD TEST SUMMARY")
print(summary.round(4).to_string(index=False))

print("\nOFFLINE VS ONLINE COMPARISON")
print(comparison.round(4).to_string(index=False))

print("\nTotal requests:", summary["requests"].sum())
print("Total failures:", summary["failures"].sum())

print("\nLoad test analysis completed successfully.")
