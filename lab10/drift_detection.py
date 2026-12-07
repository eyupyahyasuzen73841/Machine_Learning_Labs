import json
import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

BASE_DIR = Path(__file__).resolve().parent

REFERENCE_PATH = BASE_DIR / "results/reference_distribution.json"
REQUEST_LOG = BASE_DIR / "logs/requests.jsonl"
ALERT_LOG = BASE_DIR / "logs/drift_alerts.jsonl"

WINDOW_SIZE = 200
P_THRESHOLD = 0.01

def detect_drift(label="monitoring"):
    reference = json.loads(REFERENCE_PATH.read_text())

    records = [
        json.loads(line)
        for line in REQUEST_LOG.read_text().splitlines()
        if line.strip()
    ]

    valid_records = [
        record for record in records
        if record["endpoint"] == "/predict"
        and record["status_code"] == 200
        and record["input_mean"] is not None
    ]

    if len(valid_records) < WINDOW_SIZE:
        print("Not enough requests for drift detection.")
        print("Available:", len(valid_records))
        print("Required:", WINDOW_SIZE)
        return None

    recent = valid_records[-WINDOW_SIZE:]

    recent_values = [
        record["input_mean"] for record in recent
    ]

    statistic, p_value = ks_2samp(
        reference["values"],
        recent_values
    )

    drift_detected = bool(p_value < P_THRESHOLD)

    result = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "scenario": label,
        "method": "Kolmogorov-Smirnov",
        "reference_samples": len(reference["values"]),
        "recent_samples": len(recent_values),
        "reference_mean": float(
            np.mean(reference["values"])
        ),
        "recent_mean": float(np.mean(recent_values)),
        "ks_statistic": float(statistic),
        "p_value": float(p_value),
        "threshold": P_THRESHOLD,
        "drift_detected": drift_detected,
        "status": "ALERT" if drift_detected else "NORMAL"
    }

    with ALERT_LOG.open("a", encoding="utf-8") as file:
        file.write(json.dumps(result) + "\n")

    print(json.dumps(result, indent=4))

    if drift_detected:
        print("\nALERT: DATA DRIFT DETECTED!")
    else:
        print("\nNORMAL: No significant drift detected.")

    return result

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="monitoring")
    args = parser.parse_args()

    detect_drift(args.label)
