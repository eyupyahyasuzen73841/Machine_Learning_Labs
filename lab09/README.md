# Lab 09 – Benchmarking and Acceleration Concepts

**Student:** Eyüp Yahya Süzen  
**Student ID:** 73841  
**University:** Vistula University  
**Course:** Machine Learning [CII5SE039CI]  
**Group:** 01

## 1. Overview

This laboratory investigates machine learning system performance through controlled benchmarking, latency analysis, throughput scaling, CPU thread scaling, roofline-style analysis, energy estimation, and runtime comparison.

The experiments reuse the pretrained Fashion-MNIST CNN and its ONNX representation from Lab 8.

All seven laboratory tasks have been implemented, with experimental results recorded in CSV and JSON files and visualized using Matplotlib.

## 2. Learning Objectives

- Design a reproducible benchmark protocol.
- Measure inference latency percentiles and cold-start effects.
- Analyze throughput across different batch sizes.
- Evaluate CPU thread scaling against ideal linear speedup.
- Investigate computational and memory bandwidth limitations.
- Estimate energy consumption and carbon emissions using CodeCarbon.
- Compare PyTorch and ONNX Runtime under equivalent benchmark conditions.
- Interpret performance differences relative to measurement variability.

## 3. Experimental Environment

| Component | Specification |
|---|---|
| Processor | Apple M2 |
| Architecture | ARM64 |
| CPU cores | 8 |
| RAM | 8 GiB |
| Operating system | macOS 26.6.2 |
| Python | 3.11.8 |
| PyTorch | 2.15.0 |
| Torchvision | 0.29.2 |
| ONNX | 1.23.2 |
| ONNX Runtime | 1.32.0 |
| NumPy | 2.4.6 |
| Pandas | 3.1.1 |
| Matplotlib | 3.11.2 |
| CodeCarbon | 3.3.3 |
| Execution device | CPU |
| Model precision | FP32 |

## 4. Benchmark Protocol

The benchmark protocol was defined before collecting experimental measurements.

| Parameter | Value |
|---|---|
| Random seed | 42 |
| Warm-up iterations | 10 |
| Measurements per round | 100 |
| Benchmark rounds | 5 |
| Default batch size | 1 |
| Default CPU thread count | 1 |
| Batch sizes | 1, 2, 4, 8, 16, 32, 64, 128 |
| CPU thread configurations | 1, 2, 4, 8 |
| Matrix dimensions | 128, 256, 512, 1024, 2048 |
| Timing function | time.perf_counter_ns() |

The protocol specifies controlled execution conditions, consistent input preprocessing, randomized configuration order, and separation of initialization from steady-state inference.

Full protocol: [benchmark_protocol.md](benchmark_protocol.md)

## 5. Project Structure

    lab09/
    ├── README.md
    ├── report.md
    ├── benchmark_protocol.md
    ├── requirements.txt
    ├── .gitignore
    ├── model.py
    ├── latency_benchmark.py
    ├── throughput_benchmark.py
    ├── thread_scaling.py
    ├── roofline_analysis.py
    ├── energy_benchmark.py
    ├── runtime_comparison.py
    ├── checkpoints/
    │   └── teacher_baseline.pt
    ├── exports/
    │   └── teacher_baseline.onnx
    └── results/
        ├── CSV measurements
        ├── JSON summaries
        └── PNG visualizations

The Fashion-MNIST dataset is downloaded automatically when required. The local Python virtual environment and downloaded dataset are not intended to be committed to Git.

## 6. Installation

Create a Python virtual environment:

    python3.11 -m venv .venv
    source .venv/bin/activate

Install the required dependencies:

    python -m pip install -r requirements.txt

Run the experiments from the lab09 directory.

## 7. Running the Experiments

| Task | Command |
|---|---|
| Task 1 – Protocol | Read benchmark_protocol.md |
| Task 2 – Latency | python latency_benchmark.py |
| Task 3 – Throughput | python throughput_benchmark.py |
| Task 4 – Thread scaling | python thread_scaling.py |
| Task 5 – Roofline | python roofline_analysis.py |
| Task 6 – Energy | python energy_benchmark.py |
| Task 7 – Runtime comparison | python runtime_comparison.py |

Before benchmarking, connect the computer to its charger, disable Low Power Mode, and close unnecessary background applications.

Running the scripts again generates new measurements and may overwrite existing result files. Performance values may vary across executions and hardware configurations.

## 8. Task 1 – Benchmark Protocol

A written benchmark protocol defines the workload, metrics, random seed, warm-up procedure, repetitions, hardware environment, timing boundaries, experimental controls, and limitations.

The protocol is provided in benchmark_protocol.md.

## 9. Task 2 – Single-Sample Latency

Five fresh Python processes were used to evaluate cold-start effects. Each round included ten warm-up iterations and one hundred steady-state measurements.

A total of 500 steady-state latency measurements were collected.

| Metric | Result |
|---|---:|
| Mean latency | 0.295567 ms |
| Standard deviation | 0.015086 ms |
| p50 latency | 0.292354 ms |
| p95 latency | 0.325417 ms |
| p99 latency | 0.335445 ms |
| Minimum latency | 0.278709 ms |
| Maximum latency | 0.394458 ms |
| Throughput | 3383.33 samples/s |
| Median cold-start latency | 0.708917 ms |
| Median model loading time | 5.322333 ms |

The first round produced a cold-start latency of 11.4624 ms. Subsequent rounds showed substantially lower first-inference latency. Initialization and caching effects are possible explanations.

The cold-start measurement excludes model loading, which is reported separately.

**Results:**

- [Latency histogram](results/task2_latency_histogram.png)
- [Latency percentiles](results/task2_latency_percentiles.png)
- [Cold-start comparison](results/task2_cold_start_comparison.png)
- [Warm-up behavior](results/task2_warmup_behavior.png)
- [Raw measurements](results/task2_raw_latency.csv)
- [JSON summary](results/task2_latency_summary.json)

## 10. Task 3 – Batch Throughput Scaling

Eight batch sizes were evaluated using one CPU thread. A total of 4,000 timed measurements were collected.

| Batch size | Mean batch latency (ms) | Throughput (samples/s) |
|---:|---:|---:|
| 1 | 0.393524 | 2541.14 |
| 2 | 0.704814 | 2837.63 |
| 4 | 1.224941 | 3265.46 |
| 8 | 2.305032 | 3470.67 |
| 16 | 6.053958 | 2642.90 |
| 32 | 10.886231 | 2939.49 |
| 64 | 21.243356 | 3012.71 |
| 128 | 40.541681 | 3157.24 |

Batch size 8 achieved the highest observed throughput of 3470.67 samples per second, corresponding to a throughput speedup of 1.3658x relative to batch size 1.

Throughput decreased at batch size 16 and did not recover to the previous maximum within the tested range. Increasing batch size therefore did not guarantee higher performance.

**Results:**

- [Throughput scaling](results/task3_throughput_scaling.png)
- [Batch latency](results/task3_batch_latency.png)
- [Amortized processing time](results/task3_latency_per_sample.png)
- [Throughput speedup](results/task3_throughput_speedup.png)
- [Results table](results/task3_throughput_results.csv)
- [JSON summary](results/task3_summary.json)

## 11. Task 4 – CPU Thread Scaling

The model was benchmarked with CPU thread counts of 1, 2, 4, and 8. The maximum available thread count was eight.

A total of 2,000 timed measurements were collected.

| Threads | p50 latency (ms) | Measured speedup | Ideal speedup |
|---:|---:|---:|---:|
| 1 | 0.292729 | 1.0000x | 1x |
| 2 | 0.278000 | 1.0530x | 2x |
| 4 | 0.248521 | 1.1779x | 4x |
| 8 | 0.329313 | 0.8889x | 8x |

Four CPU threads achieved the lowest observed median latency.

Eight threads performed worse than one thread for this workload. Possible explanations include parallel execution overhead, workload granularity, and heterogeneous CPU cores.

**Results:**

- [Measured versus ideal speedup](results/task4_thread_speedup.png)
- [Latency comparison](results/task4_thread_latency.png)
- [Thread throughput](results/task4_thread_throughput.png)
- [Parallel efficiency](results/task4_parallel_efficiency.png)
- [Results table](results/task4_thread_scaling_results.csv)
- [JSON summary](results/task4_summary.json)

## 12. Task 5 – Roofline-Style Analysis

Five FP32 matrix multiplication sizes and one large element-wise addition workload were benchmarked.

Matrix multiplication performance was calculated using:

    FLOP/s = 2 * n^3 / execution_time

Effective memory bandwidth was calculated using:

    Bandwidth = 3 * 4 * N / execution_time

A total of 3,000 timed measurements were collected.

| Matrix size | Arithmetic intensity (FLOP/byte) | GFLOP/s |
|---:|---:|---:|
| 128 | 21.3333 | 713.92 |
| 256 | 42.6667 | 1037.78 |
| 512 | 85.3333 | 1162.06 |
| 1024 | 170.6667 | 986.46 |
| 2048 | 341.3333 | 971.68 |

### Hardware and Empirical References

| Metric | Value |
|---|---:|
| Published SoC memory bandwidth | 100 GB/s |
| Measured effective vector-add bandwidth | 64.1282 GB/s |
| Empirical compute reference | 1162.0583 GFLOP/s |
| Empirical ridge point | 18.1209 FLOP/byte |
| Vector working set | 192 MiB |

An official Apple M2 CPU FP32 peak was not established. Consequently, the roofline-style classification uses empirical workload-specific references.

The third-party single-core NEON estimate of 112 GFLOP/s is included only as an illustrative reference. It is not an official CPU peak and does not necessarily account for optimized CPU-side matrix acceleration.

All tested matrix multiplications were classified as potentially compute-bound, while element-wise addition was classified as potentially memory-bound.

These classifications are indicative rather than definitive hardware-counter measurements.

**Results:**

- [Roofline visualization](results/task5_roofline.png)
- [Matrix performance](results/task5_matrix_performance.png)
- [Matrix latency](results/task5_matrix_latency.png)
- [Memory bandwidth](results/task5_memory_bandwidth.png)
- [Workload classification](results/task5_roofline_classification.csv)
- [JSON summary](results/task5_summary.json)

## 13. Task 6 – Energy and Carbon Estimation

CodeCarbon was used to estimate the energy consumption and carbon emissions of a training workload and an inference workload.

Training used a separate CNN initialized from scratch, one epoch, 10,000 Fashion-MNIST training samples, and a batch size of 64.

Inference used the pretrained Lab 8 CNN with 50,000 repeated single-sample predictions.

| Metric | Training | Inference |
|---|---:|---:|
| Processed samples | 10000 | 50000 |
| Duration (s) | 6.985166 | 16.639049 |
| Energy (kWh) | 0.000056292 | 0.000136240 |
| Carbon emissions (kgCO2eq) | 0.000033134 | 0.000080191 |
| Energy per sample (J) | 0.020265 | 0.009809 |

Training required approximately 2.07 times more estimated energy per processed sample.

The inference run consumed more total estimated energy because it processed more samples and ran for longer.

CodeCarbon used CPU-load-based power estimation and a RAM power estimation model. The offline country-level carbon intensity was 588.6 gCO2eq/kWh for Poland.

These results are estimates, not direct electrical power measurements. Machine-level tracking may include background system activity.

**Results:**

- [Energy comparison](results/task6_energy_comparison.png)
- [Carbon comparison](results/task6_carbon_comparison.png)
- [Energy per sample](results/task6_energy_per_sample.png)
- [Training emissions](results/task6_training_emissions.csv)
- [Inference emissions](results/task6_inference_emissions.csv)
- [JSON summary](results/task6_summary.json)

## 14. Task 7 – PyTorch versus ONNX Runtime

Both runtimes were benchmarked using the same model weights, normalized input sample, CPU device, FP32 precision, batch size, warm-up count, and configured thread count.

A total of 1,000 timed measurements were collected.

| Metric | PyTorch | ONNX Runtime |
|---|---:|---:|
| p50 latency (ms) | 0.300230 | 0.290979 |
| p95 latency (ms) | 0.383144 | 0.343408 |
| p99 latency (ms) | 0.453339 | 0.402835 |
| Throughput (samples/s) | 3101.43 | 3286.41 |
| Speedup | 1.0000x | 1.0318x |
| Round p50 standard deviation (ms) | 0.018454 | 0.014279 |

### Numerical Validation

| Metric | Result |
|---|---|
| Validation samples | 1 |
| Absolute error tolerance | 0.0001 |
| Maximum absolute error | 0.000002384 |
| PyTorch prediction | 9 |
| ONNX prediction | 9 |
| Numerical validation | Passed |

### Statistical Interpretation

ONNX Runtime produced a lower median latency in all five paired benchmark rounds.

- Paired mean latency difference: 0.0078622 ms.
- Standard deviation of paired differences: 0.0074233 ms.
- Approximate 95% paired confidence interval: [-0.0013551, 0.0170795] ms.

Although the observed mean difference slightly exceeds one paired standard deviation, the confidence interval includes zero. Therefore, the experiment does not establish a statistically conclusive runtime advantage.

The comparison is limited to five paired rounds and one fixed benchmark sample.

**Results:**

- [Latency distribution](results/task7_latency_distribution.png)
- [Percentile comparison](results/task7_percentile_comparison.png)
- [Run-to-run variation](results/task7_round_variation.png)
- [Throughput comparison](results/task7_throughput_comparison.png)
- [Round-level boxplot](results/task7_round_boxplot.png)
- [Numerical validation](results/task7_numerical_validation.json)
- [Paired differences](results/task7_paired_differences.csv)
- [JSON summary](results/task7_summary.json)

## 15. Key Findings

- Single-sample steady-state median latency was approximately 0.292 ms.
- Batch size 8 provided the highest observed throughput.
- Four CPU threads provided the lowest observed median latency.
- Matrix size 512 achieved the highest measured aggregate matrix multiplication performance.
- Effective vector-add bandwidth reached approximately 64.13 GB/s.
- Matrix multiplication and vector addition exhibited different potential performance bottlenecks.
- Training required more estimated energy per processed sample than inference.
- ONNX Runtime showed a small observed latency advantage, but the statistical comparison was inconclusive.

## 16. Limitations

- Results are specific to the tested Apple M2 hardware and software environment.
- Operating system scheduling, CPU frequency, and temperature can affect benchmark results.
- Configured CPU thread counts do not independently verify internal library thread usage.
- Effective memory bandwidth is not equivalent to directly measured DRAM traffic.
- The empirical roofline is not an independently established hardware performance ceiling.
- CodeCarbon estimates energy consumption and carbon emissions.
- Runtime comparison uses a small number of paired benchmark rounds.
- Single-sample numerical validation does not establish full-dataset numerical equivalence.
- Model loading and preprocessing are excluded from steady-state inference latency.
- Compliance with physical environmental controls was not independently instrumented.

## 17. References

1. Lab Manual – Lab 9: Benchmarking and Acceleration Concepts.
2. Vijay Janapa Reddi, Introduction to Machine Learning Systems: Principles and Practices of Engineering Artificially Intelligent Systems, Chapters 11, 12 and 18.
3. Apple M2 hardware specifications: https://www.apple.com/newsroom/2022/06/apple-unveils-m2-with-breakthrough-performance-and-capabilities/
4. Third-party Apple M2 GEMM benchmarks: https://github.com/ToExperienceMore/apple-m2-gemm-benchmarks
5. PyTorch documentation: https://pytorch.org/docs/
6. ONNX Runtime documentation: https://onnxruntime.ai/docs/
7. CodeCarbon documentation: https://docs.codecarbon.io/

## 18. Completion Status

| Laboratory task | Status |
|---|---|
| Task 1 – Benchmark Protocol | Completed |
| Task 2 – Single-Sample Latency | Completed |
| Task 3 – Throughput Scaling | Completed |
| Task 4 – CPU Thread Scaling | Completed |
| Task 5 – Roofline Analysis | Completed |
| Task 6 – Energy and Carbon Estimation | Completed |
| Task 7 – Runtime Comparison | Completed |

All six experimental scripts executed successfully on the tested system. Raw measurements, summary tables, and visualizations are included in the results directory.