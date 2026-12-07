# Laboratory Report

## Lab 10 – Deployment and MLOps

**Student:** Eyup Yahya Suzen  
**Student ID:** 73841  
**University:** Vistula University  
**Course:** Machine Learning  
**Group:** 01  
**Date:** December 2026  

## 1. Abstract

This laboratory investigates the deployment and
maintenance of machine learning systems through
REST APIs, automated testing, continuous integration,
performance evaluation and data drift monitoring.

A trained Fashion-MNIST TeacherCNN model was deployed
using FastAPI and evaluated under four concurrent
workload configurations.

The model achieved 92.70% accuracy on a fixed
1000-image regression dataset, exceeding the
required acceptance threshold of 90.40%.

The REST service processed 31216 load-test requests
without observed failures.

A controlled brightness-shift experiment demonstrated
a significant change in input distribution and an
accuracy reduction of 28.50 percentage points.

Additionally, the Anatolia AI individual project
was deployed as a functional local web application
for Turkish food recognition.

## 2. Introduction

Machine learning deployment involves more than
training a model with satisfactory accuracy.

Deployed models require reliable interfaces,
automated verification, performance monitoring
and maintenance strategies.

The objective of this laboratory was to implement
these components and investigate their importance
in the machine learning lifecycle.

## 3. Experimental Environment

| Component | Configuration |
|---|---|
| Local operating system | macOS |
| Processor architecture | Apple Silicon ARM64 |
| Python | 3.11.8 |
| Inference device | CPU |
| ML framework | PyTorch |
| REST framework | FastAPI |
| Application server | Uvicorn |
| Testing framework | Pytest |
| Load testing | Locust |
| Drift detection | SciPy |
| Continuous integration | GitHub Actions |
| Remote CI environment | Linux |

## 4. Model Selection and Deployment

The FP32 TeacherCNN model from Lab 8 was selected
as the Fashion-MNIST inference model.

The model contains 997434 parameters and accepts
28 x 28 normalized grayscale images.

The output consists of ten class probabilities.

The REST API validates input dimensions, numerical
types and normalized pixel ranges.

Invalid requests return HTTP 400.

The model is loaded once during application startup
to avoid repeated checkpoint loading.

## 5. Automated Testing and Accuracy Regression

The test suite includes preprocessing unit tests,
REST API tests and an accuracy regression test.

### 5.1 Automated Test Results

| Test category | Successful tests |
|---|---:|
| Preprocessing | 5 |
| API | 10 |
| Accuracy regression | 1 |
| Total | 16 |

All sixteen local automated tests passed after
the monitoring system was integrated.

### 5.2 Regression Accuracy

A fixed subset of 1000 Fashion-MNIST test images
was selected using random seed 42.

The regression acceptance threshold was calculated
by subtracting 0.02 from the Lab 8 accuracy.

Threshold = 0.924 - 0.02 = 0.904

| Metric | Result |
|---|---:|
| Lab 8 accuracy | 92.40% |
| Required accuracy | 90.40% |
| Measured accuracy | 92.70% |
| Correct classifications | 927 |
| Incorrect classifications | 73 |
| Difference from threshold | +2.30 percentage points |

The deployed model satisfied the regression
accuracy requirement.

## 6. Performance Evaluation

Locust was used to investigate API response latency
and throughput under concurrent workloads.

Each experiment was configured for 30 seconds.

### 6.1 Load Test Results

| Users | Requests | Failures | P50 ms | P95 ms | P99 ms | RPS |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 187 | 0 | 7 | 9 | 19 | 6.33 |
| 10 | 1871 | 0 | 7 | 11 | 19 | 62.81 |
| 50 | 9679 | 0 | 3 | 8 | 24 | 324.59 |
| 100 | 19479 | 0 | 2 | 5 | 37 | 654.48 |

The total number of recorded requests was 31216,
with zero observed failures.

The highest measured throughput was approximately
654.48 requests per second at 100 virtual users.

![Latency comparison](results/load_test_latency.png)

![Throughput comparison](results/load_test_throughput.png)

### 6.2 Offline and Online Comparison

| Scenario | P50 ms | P95 ms | P99 ms |
|---|---:|---:|---:|
| Lab 9 offline | 0.2924 | 0.3254 | 0.3354 |
| Lab 10 - 1 user | 7 | 9 | 19 |
| Lab 10 - 10 users | 7 | 11 | 19 |
| Lab 10 - 50 users | 3 | 8 | 24 |
| Lab 10 - 100 users | 2 | 5 | 37 |

Online inference involves additional overhead
from HTTP communication, request validation,
serialization and response generation.

Consequently, online latency cannot be interpreted
as pure neural network execution time.

Although median latency decreased in the higher
concurrency experiments, P99 latency increased.

This demonstrates the importance of evaluating
tail latency rather than relying exclusively
on average or median measurements.

![Offline versus online latency](results/offline_online_latency.png)

The load tests were conducted before request logging
was integrated. Therefore, the measured results do
not include the overhead of the final monitoring system.

## 7. Continuous Integration

GitHub Actions was configured to install dependencies,
verify model availability, execute automated tests
and upload test reports.

Two controlled CI experiments were performed.

| Experiment | Passed | Failed | Result |
|---|---:|---:|---|
| Normal CI | 16 | 0 | Success |
| Intentional failure | 16 | 1 | Failure |

The intentional failure was introduced on a separate
branch named lab10-ci-failure.

This branch was not merged into main.

The successful experiment confirms that the
implementation can execute its tests in a Linux
environment.

The failing experiment demonstrates that CI
correctly detects unsuccessful assertions.

### CI Evidence

Successful run:
https://github.com/eyupyahyasuzen73841/Machine_Learning_Labs/actions/runs/47902793431

Intentional failure:
https://github.com/eyupyahyasuzen73841/Machine_Learning_Labs/actions/runs/47904879777

Earlier startup failures were encountered.
Their exact cause was not established, but subsequent
manual and push-triggered CI runs succeeded.

The final updated implementation still requires
post-commit CI verification.

## 8. Monitoring and Data Drift

### 8.1 Request Monitoring

The monitoring system records request timestamps,
HTTP status codes, input hashes, predictions,
confidence scores and processing latency.

Mean normalized pixel intensity is recorded
for valid prediction requests.

Logs are stored using JSON Lines format.

### 8.2 Drift Detection Method

The reference distribution was constructed from
1000 Fashion-MNIST training images.

A monitoring window of 200 valid prediction
requests was compared with this distribution.

The two-sample Kolmogorov-Smirnov test was
selected for statistical drift detection.

The significance threshold was set to 0.01.

### 8.3 Experimental Results

| Metric | Normal input | Shifted input |
|---|---:|---:|
| Samples | 200 | 200 |
| Accuracy | 93.00% | 64.50% |
| Mean confidence | 95.79% | 81.57% |
| Mean intensity | -0.405273 | 0.275863 |
| KS statistic | 0.044 | 0.917 |
| P-value | 0.894343 | 3.969929e-160 |
| Alert | No | Yes |

The controlled intensity shift produced a statistically
significant difference in the input distribution.

Accuracy decreased by 28.50 percentage points.

The monitoring system successfully generated a
drift alert for the shifted inputs.

![Input distribution](results/drift_distribution.png)

![Accuracy degradation](results/drift_accuracy.png)

![KS statistic](results/drift_ks_comparison.png)

## 9. Retraining Policy

A retraining review should be initiated when either
of the following conditions occurs:

1. Data drift is detected on three consecutive days.
2. Verified accuracy decreases by more than five
   percentage points from the Lab 8 baseline.

The corresponding accuracy threshold is below 87.40%.

Before retraining, the cause of the degradation
should be investigated and new data validated.

A replacement model must satisfy performance and
regression requirements before deployment.

The previous checkpoint should remain available
for rollback.

Automatic retraining and daily scheduling are
not implemented in the current laboratory.

## 10. Hidden Technical Debt

### 10.1 Training-Serving Skew

Differences between training and inference
preprocessing can produce incorrect predictions.

Input schema validation, shared preprocessing
procedures and regression tests reduce this risk.

However, numerical range validation alone cannot
guarantee that client-side normalization is correct.

### 10.2 Data Dependencies

Machine learning models depend on the statistical
properties of their training data.

Changes in data sources or image characteristics
may reduce prediction quality.

The controlled drift experiment demonstrated this
risk through significant accuracy degradation.

Reference distributions, monitoring, reliable labels
and retraining policies help manage this dependency.

## 11. Individual Project – Anatolia AI

Anatolia AI is an image recognition application
for 25 traditional Turkish food categories.

The prototype integrates a trained MobileNetV3-Small
model, FastAPI and a browser-based user interface.

The application accepts food images and presents
predicted classes, confidence scores, top-three
predictions and latency measurements.

### 11.1 Baseline Model Performance

| Metric | Result |
|---|---:|
| Architecture | MobileNetV3-Small |
| Precision | FP32 |
| Classes | 25 |
| Test images | 1144 |
| Accuracy | 84.27% |
| Top-3 accuracy | 95.28% |
| Macro F1-score | 84.01% |
| Model size | 6.30 MB |
| Mean CPU inference latency | 43.39 ms |

### 11.2 Web Application Demonstration

| Image | Prediction | Confidence | Inference ms |
|---|---|---:|---:|
| Manti | Manti | 99.96% | 65.25 |
| Baklava | Baklava | 99.98% | 62.55 |
| Lahmacun | Lahmacun | 99.51% | 59.11 |

All three selected images were correctly classified.

The mean inference latency was approximately
62.30 ms across the three demonstration requests.

These examples demonstrate the functionality of
the web application, rather than generalization
accuracy on an independent evaluation dataset.

Their independence from the training dataset
has not been verified.

### 11.3 Automated API Testing

Nine automated API tests were implemented for
the individual project.

All nine tests passed locally in 3.71 seconds.

The tests cover model availability, supported
classes, model information, homepage rendering,
valid images and invalid file handling.

### 11.4 Project Limitations

The model currently achieves 84.27% test accuracy,
which is below the target of 85%.

The baseline model size and CPU inference targets
were achieved.

The prototype uses the original FP32 model.
Quantization and ONNX optimization remain future work.

The application is deployed locally on port 8001.
Public cloud deployment is not implemented.

## 12. Discussion

The experiments demonstrate that model accuracy
alone is insufficient to evaluate a deployed
machine learning system.

The Fashion-MNIST service satisfied the regression
threshold, while load testing demonstrated reliable
operation under the tested local workloads.

Continuous integration detected both successful
and deliberately unsuccessful test outcomes.

The monitoring experiment demonstrated how
distribution changes can cause significant
performance degradation.

The Anatolia AI prototype extended these principles
to a practical image recognition application.

The main limitations include local deployment,
short load-test durations, monitoring based on
a single statistical feature and the absence of
automated production retraining.

## 13. Future Work

- Evaluate longer load-test durations.
- Measure monitoring overhead.
- Monitor additional statistical input features.
- Automate daily drift evaluation.
- Improve production observability.
- Improve Anatolia AI classification accuracy.
- Evaluate quantization and ONNX optimization.
- Reduce the individual model size.
- Investigate public deployment.

## 14. Conclusion

Lab 10 demonstrates the integration of model serving,
automated testing, continuous integration, load testing
and monitoring within the machine learning lifecycle.

The Fashion-MNIST model exceeded its regression
accuracy requirement.

All 31216 recorded load-test requests completed
without observed failures.

The controlled drift experiment produced a valid
monitoring alert and demonstrated substantial
accuracy degradation.

Anatolia AI was deployed as a working local
web prototype and passed all nine automated
API tests.

Together, these results demonstrate the importance
of testing, deployment, observability and maintenance
in practical machine learning systems.

## 15. References

1. Machine Learning Lab 10: Deployment and MLOps,
   Vistula University, 2026.
2. Lab 8 model evaluation results.
3. Lab 9 offline latency benchmark results.
4. PyTorch documentation:
   https://pytorch.org/docs/
5. FastAPI documentation:
   https://fastapi.tiangolo.com/
6. Pytest documentation:
   https://docs.pytest.org/
7. Locust documentation:
   https://docs.locust.io/
8. GitHub Actions documentation:
   https://docs.github.com/actions
9. SciPy KS two-sample test documentation:
   https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html
10. TurkishFoods-25 dataset:
    https://huggingface.co/datasets/yunusserhat/TurkishFoods-25

