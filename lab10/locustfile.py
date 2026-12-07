import json
import random
from pathlib import Path

from locust import HttpUser, task, between

BASE_DIR = Path(__file__).resolve().parent

PAYLOADS = json.loads(
    (BASE_DIR / "data/load_payloads.json").read_text()
)

class InferenceUser(HttpUser):
    wait_time = between(0.1, 0.2)

    @task
    def predict_image(self):
        payload = random.choice(PAYLOADS)

        with self.client.post(
            "/predict",
            json=payload,
            catch_response=True,
            timeout=30
        ) as response:

            if response.status_code != 200:
                response.failure(
                    f"HTTP {response.status_code}"
                )
                return

            try:
                result = response.json()

                if len(result["probabilities"]) != 10:
                    response.failure("Invalid prediction")
                else:
                    response.success()

            except (ValueError, KeyError, TypeError):
                response.failure("Invalid response")
