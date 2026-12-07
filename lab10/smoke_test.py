import json
from pathlib import Path
import httpx

BASE_URL = "http://127.0.0.1:8000"

valid_image = [[0.0] * 28 for _ in range(28)]

tests = [
    ("Valid input", {"image": valid_image}, 200),
    ("Invalid shape", {"image": [[0.0] * 10]}, 400),
    ("Invalid range", {"image": [[2.0] * 28 for _ in range(28)]}, 400),
    ("Missing image", {}, 400),
    ("Invalid data type", {"image": [["abc"] * 28 for _ in range(28)]}, 400)
]

results = []

with httpx.Client(timeout=30) as client:
    health = client.get(f"{BASE_URL}/health")
    assert health.status_code == 200
    assert health.json()["model_loaded"] is True

    print("Health check: PASSED")

    for name, payload, expected in tests:
        response = client.post(
            f"{BASE_URL}/predict",
            json=payload
        )

        passed = response.status_code == expected

        result = {
            "test": name,
            "expected_status": expected,
            "actual_status": response.status_code,
            "passed": passed
        }

        if expected == 200 and passed:
            prediction = response.json()

            assert len(prediction["probabilities"]) == 10
            assert abs(sum(prediction["probabilities"]) - 1) < 1e-5

            result["prediction"] = prediction

            print(json.dumps(prediction, indent=4))

        results.append(result)

        print(
            f"{name}: "
            f"{'PASSED' if passed else 'FAILED'} "
            f"(HTTP {response.status_code})"
        )

output = Path("results/api_smoke_tests.json")
output.parent.mkdir(exist_ok=True)
output.write_text(json.dumps(results, indent=4))

passed_count = sum(r["passed"] for r in results)

print(f"\nTests passed: {passed_count}/{len(tests)}")

assert all(r["passed"] for r in results)

print("API smoke tests completed successfully.")
