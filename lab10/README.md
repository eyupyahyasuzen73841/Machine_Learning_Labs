# Lab 10 – Deployment and MLOps

## Student Information

- Name: Eyup Yahya Suzen
- Student ID: 73841
- University: Vistula University
- Course: Machine Learning
- Group: 01
- Date: December 2026

## Objectives

- Deploy a trained machine learning model using FastAPI.
- Validate API inputs and outputs.
- Implement automated testing and accuracy regression.
- Evaluate API performance under concurrent workloads.
- Implement continuous integration with GitHub Actions.
- Monitor prediction requests and detect data drift.
- Define a retraining policy.
- Identify hidden technical debt.
- Deploy an individual project prototype.

## Task 1 – Model Selection and Input Schema

The FP32 TeacherCNN checkpoint from Lab 8 was selected
for deployment.

| Property | Value |
|---|---|
| Model | TeacherCNN |
| Dataset | Fashion-MNIST |
| Precision | FP32 |
| Parameters | 997434 |
| Device | CPU |
| Input shape | 1 x 1 x 28 x 28 |
| Input type | Float32 |
| Normalized range | [-1, 1] |
| Output | 10 class probabilities |
| Lab 8 accuracy | 92.40% |

The API expects already normalized grayscale images.
The model is loaded once during application startup.

## Task 2 – FastAPI REST Service

The application provides two main endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | /health | Verify service and model availability |
| POST | /predict | Generate image classification predictions |

The prediction endpoint returns:

- Predicted class ID
- Class name
- Confidence score
- Ten class probabilities
- Inference latency

Invalid input shape, data types, missing fields and
out-of-range pixel values return HTTP 400.

All five prediction smoke tests passed.

## Task 3 – Automated Testing

Testing was implemented using Pytest and FastAPI TestClient.

| Test category | Passed |
|---|---:|
| Preprocessing tests | 5 |
| API tests | 10 |
| Accuracy regression | 1 |
| Total | 16 |

Final local result: 16 passed, 1 warning in 2.22 seconds.

### Accuracy Regression

A fixed subset of 1000 Fashion-MNIST test images was
selected using seed 42.

| Metric | Result |
|---|---:|
| Lab 8 accuracy | 92.40% |
| Acceptance threshold | 90.40% |
| Regression accuracy | 92.70% |
| Correct predictions | 927 |
| Incorrect predictions | 73 |
| Regression test | PASSED |

The deployed model satisfies the accuracy regression
requirement.

Evidence:
- [Regression results](results/regression_results.json)
- [Final test report](results/final_tests.xml)
- [Fixed test indices](results/regression_test_indices.json)

## Task 4 – Locust Load Testing

The REST API was evaluated with 1, 10, 50 and 100
concurrent virtual users.

Each workload was configured for 30 seconds.

| Users | Requests | Failures | P50 (ms) | P95 (ms) | P99 (ms) | Requests/s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 187 | 0 | 7 | 9 | 19 | 6.33 |
| 10 | 1871 | 0 | 7 | 11 | 19 | 62.81 |
| 50 | 9679 | 0 | 3 | 8 | 24 | 324.59 |
| 100 | 19479 | 0 | 2 | 5 | 37 | 654.48 |

Total requests: 31216

Total failures: 0

Observed failure rate: 0%

### Offline vs Online Latency

| Scenario | P50 (ms) | P95 (ms) | P99 (ms) |
|---|---:|---:|---:|
| Lab 9 offline | 0.2924 | 0.3254 | 0.3354 |
| Lab 10 - 1 user | 7 | 9 | 19 |
| Lab 10 - 10 users | 7 | 11 | 19 |
| Lab 10 - 50 users | 3 | 8 | 24 |
| Lab 10 - 100 users | 2 | 5 | 37 |

Online latency includes HTTP communication, request
validation, JSON processing and response generation.

Offline latency measures model inference only.

The decrease in median latency at higher concurrency
should not be interpreted as proof that individual
requests become inherently faster.

P99 latency increased to 37 ms at 100 users.

The load tests were performed before request logging
was integrated. They do not measure the additional
overhead of the final monitoring system.

### Performance Graphs

![Load test latency](results/load_test_latency.png)

![Load test throughput](results/load_test_throughput.png)

![Offline and online latency](results/offline_online_latency.png)

Additional evidence:
- [Load test summary](results/load_test_summary.csv)
- [Offline and online comparison](results/offline_online_comparison.csv)

## Task 5 – GitHub Actions CI

A continuous integration workflow was implemented to:

1. Check out the repository.
2. Configure Python.
3. Install dependencies.
4. Verify the model artifact.
5. Execute automated tests.
6. Upload test results.

### Successful CI Experiment

- Branch: main
- Workflow run: 3
- Result: Success
- Tests: 16 passed
- Test execution time: 7.52 seconds
- Total workflow duration: 47 seconds

[Successful GitHub Actions run](https://github.com/eyupyahyasuzen73841/Machine_Learning_Labs/actions/runs/47902793431)

An additional automatic CI run triggered by a push
also completed successfully.

### Intentional Failure Experiment

A separate branch named lab10-ci-failure was created.

An intentionally failing assertion was added to
demonstrate that CI correctly detects test failures.

- Workflow run: 5
- Tests: 16 passed, 1 failed
- Test execution time: 7.94 seconds
- Result: Failure
- Exit code: 1

[Intentional failure GitHub Actions run](https://github.com/eyupyahyasuzen73841/Machine_Learning_Labs/actions/runs/47904879777)

The intentionally failing branch was not merged
into the main branch.

Earlier workflow startup failures were followed
by successful CI runs. Their exact cause was not
confirmed.

## Task 6 – Monitoring and Data Drift

### Request Logging

Each API request is recorded in:

logs/requests.jsonl

The monitoring system records:

- UTC timestamp
- Endpoint and HTTP method
- HTTP status code
- Input SHA-256 hash when available
- Prediction and confidence when available
- Request processing latency
- Mean normalized pixel intensity

Raw images are not stored in the request logs.

### Reference Distribution

A reference distribution was created using 1000
Fashion-MNIST training images.

| Property | Value |
|---|---:|
| Reference samples | 1000 |
| Seed | 42 |
| Reference mean | -0.422318 |
| Reference standard deviation | 0.258304 |
| Monitoring window | 200 valid predictions |

### Drift Detection

The two-sample Kolmogorov-Smirnov test compares
recent input statistics against the training reference.

An alert is generated when the p-value is below 0.01.

### Drift Simulation

Two experiments were performed using 200 images each:

1. Normal images.
2. Images with a normalized intensity shift of +0.8,
   clipped to the valid range.

| Metric | Normal | Shifted |
|---|---:|---:|
| Samples | 200 | 200 |
| Accuracy | 93.00% | 64.50% |
| Mean confidence | 95.79% | 81.57% |
| Mean input intensity | -0.405273 | 0.275863 |
| KS statistic | 0.044 | 0.917 |
| P-value | 0.894343 | 3.969929e-160 |
| Drift detected | No | Yes |

Accuracy degradation: 28.50 percentage points.

The controlled experiment generated the expected
drift alert.

The request log contained 406 entries at the end
of the simulation, including six smoke-test requests.

### Drift Graphs

![Input distribution](results/drift_distribution.png)

![Accuracy degradation](results/drift_accuracy.png)

![KS comparison](results/drift_ks_comparison.png)

Evidence:
- [Reference distribution](results/reference_distribution.json)
- [Drift summary](results/drift_summary.csv)
- [Drift simulation](results/drift_simulation.json)
- [Drift alert log](logs/drift_alerts.jsonl)
- [Request log](logs/requests.jsonl)

### Retraining Policy

Initiate a retraining review when either condition
is satisfied:

- Drift is detected on three consecutive days.
- Verified accuracy drops more than five percentage
  points below the Lab 8 baseline.

The accuracy-based trigger is below 87.40%.

The policy includes data validation, retraining,
automated testing, deployment approval and rollback.

[Full retraining policy](RETRAINING_POLICY.md)

### Hidden Technical Debt

Two sources of technical debt were identified:

1. Training-serving skew.
2. Data dependencies and distribution drift.

Mitigation strategies and limitations are documented in
[TECHNICAL_DEBT.md](TECHNICAL_DEBT.md).

## Task 7 – Individual Project Milestone

### Anatolia AI

Anatolia AI is a Turkish food recognition application
that uses a trained MobileNetV3-Small model.

| Metric | Result |
|---|---:|
| Supported food categories | 25 |
| Test samples | 1144 |
| Test accuracy | 84.27% |
| Top-3 accuracy | 95.28% |
| Macro F1 | 84.01% |
| Model size | 6.30 MB |
| Baseline mean CPU inference | 43.39 ms |
| Automated API tests | 9/9 |
| Selected demo predictions | 3/3 |

The prototype provides a web interface for image
upload, prediction, confidence visualization,
top-three predictions and latency measurements.

The prototype runs locally on port 8001.

[Individual Project README](individual_project/README.md)

## Installation

From the repository root:

```bash
cd lab10
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-ci.txt
python -m pip install locust
```

## Running the REST Service

```bash
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Health endpoint:

http://127.0.0.1:8000/health

Swagger documentation:

http://127.0.0.1:8000/docs

## Running Automated Tests

```bash
export SSL_CERT_FILE="$(python -m certifi)"
LAB10_REQUEST_LOG=/tmp/lab10_pytest_requests.jsonl python -m pytest tests/ -v
```

The Fashion-MNIST dataset may be downloaded
during the initial regression test.

## Reproducing Load Tests

With the REST service running in another terminal:

```bash
python prepare_load_data.py

for users in 1 10 50 100; do
    locust -f locustfile.py \
        --headless \
        --host http://127.0.0.1:8000 \
        -u "$users" \
        -r "$users" \
        -t 30s \
        --reset-stats \
        --stop-timeout 5 \
        --csv "results/locust_$users" \
        --html "results/locust_$users.html"
done

python analyze_load_tests.py
```

## Reproducing Drift Detection

```bash
python prepare_reference.py
python simulate_drift.py
python analyze_drift.py
```

The REST API must be running with request logging
enabled. No unrelated prediction requests should
be sent during the controlled simulation.

## Running Anatolia AI

```bash
cd individual_project
python -m pip install -r requirements.txt
python -m uvicorn food_api:app --host 127.0.0.1 --port 8001
```

Open:

http://127.0.0.1:8001/

## Limitations

- Deployment is local rather than publicly hosted.
- Docker deployment was not implemented.
- Load testing was conducted on a local machine.
- Request logging was integrated after the load tests.
- Drift monitoring uses one statistical input feature.
- Daily monitoring and retraining are not automated.
- The Anatolia AI accuracy target of 85% remains unmet.
- Anatolia AI model optimization remains future work.
- Final CI verification of the updated implementation
  is pending at the time of documentation.

## Conclusion

Lab 10 demonstrates the integration of model serving,
automated testing, continuous integration, load testing
and monitoring into the machine learning lifecycle.

The Fashion-MNIST service satisfied the regression
accuracy threshold and completed 31216 load-test
requests without observed failures.

The controlled drift experiment demonstrated how
changes in input distribution can degrade accuracy
and trigger monitoring alerts.

Anatolia AI demonstrates the deployment of the
individual project as a functional local web prototype.

## Author

Eyup Yahya Suzen
Student ID: 73841
Vistula University
2026

## Screenshot Evidence

- [Lab 10 Screenshot Gallery](screenshots/README.md)
- [Anatolia AI Screenshot Gallery](individual_project/screenshots/README.md)

### Final CI Verification

Final CI run #6 completed successfully.

- Fashion-MNIST: 16/16 tests passed.
- Anatolia AI: 9/9 tests passed.
- Total: 25/25 tests passed.

[Final GitHub Actions Run](https://github.com/eyupyahyasuzen73841/Machine_Learning_Labs/actions/runs/47909686184)

![Final CI Success](screenshots/github_actions/final_workflow_success.png)
