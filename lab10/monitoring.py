import os
import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone
from threading import Lock

BASE_DIR = Path(__file__).resolve().parent

LOG_PATH = Path(
    os.environ.get(
        "LAB10_REQUEST_LOG",
        str(BASE_DIR / "logs/requests.jsonl")
    )
)

LOG_LOCK = Lock()

def get_input_hash(tensor):
    array = tensor.detach().cpu().numpy()
    return hashlib.sha256(
        array.astype("<f4").tobytes()
    ).hexdigest()

def log_request(
    endpoint,
    method,
    status_code,
    latency_ms,
    input_hash=None,
    prediction=None,
    confidence=None,
    input_mean=None
):
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "endpoint": endpoint,
        "method": method,
        "status_code": status_code,
        "input_hash": input_hash,
        "prediction": prediction,
        "confidence": confidence,
        "latency_ms": round(latency_ms, 4),
        "input_mean": input_mean
    }

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    with LOG_LOCK:
        with LOG_PATH.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")

    return record
