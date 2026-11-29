# Lab 09 – Benchmarking and Acceleration Concepts

## Laboratory Report

**Student:** Eyüp Yahya Süzen  
**Student ID:** 73841  
**University:** Vistula University  
**Course:** Machine Learning [CII5SE039CI]  
**Group:** 01  
**Specialization:** Engineering of Artificial Intelligence  
**Experiment Date:** 29 November 2026

---

## Abstract

This laboratory investigates the performance and efficiency of machine learning systems through reproducible benchmarking. A pretrained Fashion-MNIST convolutional neural network from Lab 8 was evaluated on an Apple M2 processor using single-sample latency measurements, batch throughput scaling, CPU thread scaling, roofline-style analysis, energy and carbon estimation, and runtime comparison.

A total of 10,500 timed benchmark measurements were collected across Tasks 2, 3, 4, 5, and 7, excluding warm-up iterations and the separate energy experiments.

The results indicate that increasing computational resources does not necessarily produce proportional performance improvements. Batch size 8 achieved the highest observed throughput, while four CPU threads achieved the lowest observed median inference latency. Roofline-style analysis identified different potential bottlenecks for matrix multiplication and element-wise addition. ONNX Runtime demonstrated a small observed latency advantage over PyTorch, but the approximate confidence interval did not establish a conclusive performance difference.

## 1. Introduction

Machine learning system performance depends on both model architecture and the underlying hardware and software environment.

Accuracy alone is insufficient when evaluating a machine learning application for practical deployment. Latency, throughput, memory bandwidth, computational efficiency, energy consumption, and runtime variability must also be considered.

The objectives of this laboratory are to:

- Establish a controlled benchmark protocol.
- Evaluate inference latency distributions.
- Investigate batch size and CPU thread scaling.
- Analyze computational and memory limitations.
- Estimate energy consumption and carbon emissions.
- Compare inference runtimes under equivalent conditions.
- Interpret experimental results with appropriate statistical limitations.

## 2. Experimental Environment

### 2.1 Hardware

| Component | Specification |
|---|---|
| CPU | Apple M2 |
| Architecture | ARM64 |
| Performance cores | 4 |
| Efficiency cores | 4 |
| Physical cores | 8 |
| Logical cores | 8 |
| Unified memory | 8 GiB |
| Published SoC memory bandwidth | 100 GB/s |
| Execution device | CPU |

### 2.2 Software

| Component | Version |
|---|---|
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

### 2.3 Model and Dataset

The experiments use the pretrained teacher CNN from Lab 8.

The model performs image classification on Fashion-MNIST, which consists of grayscale clothing images with ten output classes.

The preprocessing procedure includes conversion to tensors and normalization using a mean of 0.5 and a standard deviation of 0.5.

| Property | Value |
|---|---|
| Architecture | TeacherCNN |
| Dataset | Fashion-MNIST |
| Input dimensions | 1 × 28 × 28 |
| Output classes | 10 |
| Model precision | FP32 |
| PyTorch checkpoint | teacher_baseline.pt |
| ONNX representation | teacher_baseline.onnx |

The original pretrained checkpoint was preserved throughout the experiments.

---

## 3. Task 1 – Controlled Benchmark Protocol (15 points)

### 3.1 Objective

The objective is to define a reproducible measurement procedure before collecting performance results.

### 3.2 Benchmark Configuration

| Parameter | Configuration |
|---|---|
| Random seed | 42 |
| Warm-up iterations | 10 |
| Timed repetitions per configuration and round | 100 |
| Benchmark rounds | 5 |
| Default batch size | 1 |
| Default CPU threads | 1 |
| Inter-operation threads | 1 |
| Timing function | time.perf_counter_ns() |
| Precision | FP32 |
| Execution device | CPU |

Five benchmark rounds were selected to provide information about measurement variability rather than relying on a single measurement sequence.

### 3.3 Benchmark Checklist

The protocol addresses the following benchmark design components:

- **Workload:** Fashion-MNIST CNN inference.
- **Metrics:** Latency percentiles, throughput, speedup, computational performance, memory bandwidth, and estimated energy consumption.
- **Granularity:** Individual inference calls, batches, and selected computational operations.
- **Repeatability:** Fixed random seeds, consistent inputs, and documented software versions.
- **Measurement boundaries:** Initialization and preprocessing excluded from steady-state inference timing.
- **Warm-up:** Ten warm-up iterations before timed repetitions.
- **Environmental controls:** Charger connection, unnecessary applications closed, and Low Power Mode disabled as prescribed execution conditions.
- **Statistical analysis:** Multiple benchmark rounds, standard deviations, percentiles, and paired runtime differences.
- **Transparency:** Raw measurements and experimental limitations retained.

Physical compliance with the environmental conditions was not independently instrumented.

### 3.4 Measurement Procedure

Input preparation is performed outside the timed region. Models are placed in evaluation mode, and gradient computation is disabled during inference.

Configuration order is randomized where applicable using seed 42.

Cold-start measurements are separated from steady-state inference measurements.

### 3.5 Deliverable

The original benchmark protocol is available in:

[benchmark_protocol.md](benchmark_protocol.md)

---

## 4. Task 2 – Single-Sample Latency and Cold Start (20 points)

### 4.1 Objective

The objective is to measure the latency distribution of individual inference operations and investigate cold-start behavior.

### 4.2 Methodology

A fixed normalized Fashion-MNIST test image was selected using random seed 42.

Five fresh Python processes were created. In each process:

1. The pretrained model was loaded.
2. Model loading time was recorded separately.
3. The first inference was measured before warm-up.
4. Ten warm-up iterations were performed.
5. One hundred steady-state inference measurements were collected.

The total number of steady-state measurements was 500.

Latency was calculated as the difference between the start and end timestamps of an inference operation.

Throughput was calculated as:

Throughput = Number of processed samples / Total measured inference time

### 4.3 Experimental Results

| Metric | Result |
|---|---:|
| Number of measurements | 500 |
| Mean latency | 0.295567 ms |
| Standard deviation | 0.015086 ms |
| Minimum latency | 0.278709 ms |
| Maximum latency | 0.394458 ms |
| p50 latency | 0.292354 ms |
| p95 latency | 0.325417 ms |
| p99 latency | 0.335445 ms |
| Throughput | 3383.33 samples/s |
| Median cold-start latency | 0.708917 ms |
| Median model loading time | 5.322333 ms |
| Round median standard deviation | 0.011105 ms |

### 4.4 Cold-Start Results

| Round | First inference (ms) | Steady-state p50 (ms) |
|---:|---:|---:|
| 1 | 11.4624 | 0.2900 |
| 2 | 0.5899 | 0.2975 |
| 3 | 0.7089 | 0.3103 |
| 4 | 0.7680 | 0.2832 |
| 5 | 0.6208 | 0.2847 |

The median of the round-level cold-start-to-steady-state latency ratios was approximately 2.285.

The first round showed a substantially higher cold-start latency than the remaining rounds.

Potential explanations include initial runtime initialization, computational library setup, operating system caching, and memory initialization.

The exact contribution of each factor was not measured independently.

### 4.5 Latency Distribution

![Latency histogram](results/task2_latency_histogram.png)

![Latency percentiles](results/task2_latency_percentiles.png)

The p95 and p99 values are higher than the median latency, demonstrating the importance of reporting tail latency instead of relying only on average inference time.

### 4.6 Cold-Start Visualization

![Cold-start comparison](results/task2_cold_start_comparison.png)

![Warm-up behavior](results/task2_warmup_behavior.png)

### 4.7 Conclusion

The tested CNN achieved sub-millisecond steady-state single-sample inference on the Apple M2 CPU.

Cold-start effects were visible, particularly during the first benchmark round. All measured values were retained without removing the unusually high first-inference result.

---

## 5. Task 3 – Batch Throughput Scaling (15 points)

### 5.1 Objective

The objective is to evaluate how increasing batch size affects throughput and identify the point at which performance improvements diminish.

### 5.2 Methodology

The following batch sizes were tested:

1, 2, 4, 8, 16, 32, 64, and 128.

A fixed collection of 128 randomly selected Fashion-MNIST test images was prepared outside the timed region.

Smaller batches were constructed from prefixes of this collection.

Each configuration was measured using ten warm-up iterations and one hundred timed repetitions across five rounds.

The total number of timed measurements was 4,000.

CPU thread count was fixed at one.

Throughput was calculated as:

Throughput = Batch size × Number of repetitions / Total measured time in seconds

Throughput speedup was calculated as:

Speedup(B) = Throughput(B) / Throughput(1)

Scaling efficiency was calculated as:

Efficiency(B) = Speedup(B) / B × 100%

### 5.3 Experimental Results

| Batch | Mean latency (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Throughput (samples/s) |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.393524 | 0.380834 | 0.515400 | 0.815079 | 2541.14 |
| 2 | 0.704814 | 0.730542 | 0.843006 | 1.057442 | 2837.63 |
| 4 | 1.224941 | 1.224812 | 1.475348 | 2.054832 | 3265.46 |
| 8 | 2.305032 | 2.229563 | 2.514740 | 3.821407 | 3470.67 |
| 16 | 6.053958 | 6.016604 | 6.343683 | 6.556018 | 2642.90 |
| 32 | 10.886231 | 10.848647 | 11.404996 | 11.810944 | 2939.49 |
| 64 | 21.243356 | 20.587208 | 21.968088 | 27.207040 | 3012.71 |
| 128 | 40.541681 | 39.996188 | 41.934827 | 43.432411 | 3157.24 |

### 5.4 Scaling Efficiency

| Batch size | Throughput speedup | Scaling efficiency |
|---:|---:|---:|
| 1 | 1.0000x | 100.00% |
| 2 | 1.1167x | 55.83% |
| 4 | 1.2850x | 32.13% |
| 8 | 1.3658x | 17.07% |
| 16 | 1.0400x | 6.50% |
| 32 | 1.1568x | 3.61% |
| 64 | 1.1856x | 1.85% |
| 128 | 1.2425x | 0.97% |

### 5.5 Visualization

![Throughput scaling](results/task3_throughput_scaling.png)

![Batch latency](results/task3_batch_latency.png)

![Throughput speedup](results/task3_throughput_speedup.png)

![Amortized processing time](results/task3_latency_per_sample.png)

### 5.6 Performance Saturation

Batch size 8 achieved the highest observed throughput of 3470.67 samples per second.

Compared with batch size 1, this represents a throughput improvement of approximately 36.58%.

Increasing the batch size from 8 to 16 reduced throughput by approximately 23.85%.

Throughput partially recovered at larger batch sizes but did not exceed the maximum observed at batch size 8.

A throughput gain below 5% was selected as a descriptive indicator of diminishing returns. This threshold is an experimental analysis choice rather than a requirement specified by the laboratory manual.

Potential explanations include memory pressure, cache behavior, operator implementation, and computational scheduling. These mechanisms were not individually profiled.

### 5.7 Conclusion

Batch size 8 was the best observed throughput configuration within the tested range.

Larger batches increased batch latency and did not guarantee higher throughput. The optimal batch size therefore depends on the workload and deployment requirements.

The results do not establish that batch size 8 is universally optimal across different hardware or workloads.

---

## 6. Task 4 – CPU Thread Scaling (15 points)

### 6.1 Objective

The objective is to evaluate CPU parallelism and compare measured speedup with ideal linear scaling.

### 6.2 Methodology

The requested CPU thread counts were 1, 2, 4, 8, and the maximum available count.

The Apple M2 provides eight logical CPU cores. Therefore, the maximum configuration is identical to the eight-thread configuration.

The tested configurations were:

1, 2, 4, and 8 threads.

Batch size was fixed at one.

Each configuration was executed in a fresh Python process for each round.

The total number of timed measurements was 2,000.

Speedup was calculated as:

Speedup(T) = p50 latency with one thread / p50 latency with T threads

Parallel efficiency was calculated as:

Efficiency(T) = Speedup(T) / T × 100%

### 6.3 Experimental Results

| Threads | p50 (ms) | p95 (ms) | p99 (ms) | Throughput (samples/s) |
|---:|---:|---:|---:|---:|
| 1 | 0.292729 | 0.309973 | 0.318693 | 3396.10 |
| 2 | 0.278000 | 0.353752 | 0.360718 | 3483.45 |
| 4 | 0.248521 | 0.314813 | 0.339168 | 3846.45 |
| 8 | 0.329313 | 0.383390 | 0.412319 | 3007.68 |

### 6.4 Speedup and Parallel Efficiency

| Threads | Measured speedup | Ideal speedup | Parallel efficiency |
|---:|---:|---:|---:|
| 1 | 1.0000x | 1x | 100.00% |
| 2 | 1.0530x | 2x | 52.65% |
| 4 | 1.1779x | 4x | 29.45% |
| 8 | 0.8889x | 8x | 11.11% |

### 6.5 Visualization

![CPU thread speedup](results/task4_thread_speedup.png)

![CPU thread latency](results/task4_thread_latency.png)

![CPU thread throughput](results/task4_thread_throughput.png)

![Parallel efficiency](results/task4_parallel_efficiency.png)

### 6.6 Discussion

Four CPU threads achieved the lowest observed median latency of 0.248521 ms.

The corresponding speedup was approximately 1.178x relative to the single-thread configuration.

Eight threads resulted in higher median latency than one thread.

Possible explanations include:

- Thread scheduling and synchronization overhead.
- Limited parallelism in a small single-sample workload.
- Differences between performance and efficiency cores.
- Shared memory and cache resources.
- Runtime-specific operator implementations.

The Apple M2 uses heterogeneous CPU cores, so ideal linear speedup is an illustrative comparison rather than a realistic guarantee.

The configured PyTorch thread count does not independently establish the number of threads used internally by every computational library.

### 6.7 Conclusion

Four threads provided the best observed performance for this workload.

Using all available CPU threads was not the most efficient configuration. CPU resource allocation should therefore be determined experimentally.

---

## 7. Task 5 – Roofline-Style Analysis (25 points)

### 7.1 Objective

The objective is to evaluate computational performance and effective memory bandwidth and classify workloads according to their potential performance bottlenecks.

### 7.2 Matrix Multiplication Methodology

Square FP32 matrices of the following dimensions were tested:

128, 256, 512, 1024, and 2048.

Inputs and output tensors were allocated before timing.

Each matrix multiplication was benchmarked using ten warm-up iterations, one hundred timed repetitions, and five rounds.

The approximate floating-point operation count for multiplying two square matrices is:

FLOPs = 2 × n³

Achieved computational performance is:

FLOP/s = 2 × n³ / Execution time in seconds

The minimum algorithmic data movement was approximated as:

Bytes = 3 × 4 × n²

This includes two FP32 input matrices and one FP32 output matrix.

The corresponding idealized arithmetic intensity is:

Arithmetic intensity = 2 × n³ / (12 × n²)

Arithmetic intensity = n / 6 FLOP/byte

Actual memory traffic may exceed this minimum estimate.

### 7.3 Matrix Multiplication Results

| Matrix size | Median time (ms, approximate) | GFLOP/s | Arithmetic intensity |
|---:|---:|---:|---:|
| 128 | 0.006 | 713.924 | 21.333 |
| 256 | 0.032 | 1037.777 | 42.667 |
| 512 | 0.231 | 1162.058 | 85.333 |
| 1024 | 2.177 | 986.461 | 170.667 |
| 2048 | 17.681 | 971.685 | 341.333 |

Matrix size 512 achieved the highest observed computational performance.

### 7.4 Memory Bandwidth Methodology

Element-wise addition was used to investigate effective memory bandwidth.

The operation was:

C = A + B

Each vector contained 16,777,216 FP32 elements.

The approximate memory traffic was calculated as:

Bytes = 3 × 4 × N

This represents reading two input vectors and writing one output vector.

The total algorithmic working set was 192 MiB.

Effective bandwidth was calculated as:

Bandwidth = 3 × 4 × N / Execution time

The arithmetic intensity of vector addition was:

Arithmetic intensity = N / (12 × N)

Arithmetic intensity = 0.083333 FLOP/byte

### 7.5 Memory Bandwidth Results

| Metric | Result |
|---|---:|
| Vector elements | 16,777,216 |
| Working set | 192 MiB |
| Median execution time | Approximately 3.139 ms |
| Effective memory bandwidth | 64.128237 GB/s |
| Published SoC bandwidth | 100 GB/s |
| Percentage of published bandwidth | 64.13% |
| Achieved vector-add performance | 5.344020 GFLOP/s |

The measured effective bandwidth represents algorithmic data movement divided by execution time. It is not a direct measurement of physical DRAM traffic.

### 7.6 Published Hardware Peak and Reference Selection

Apple publishes a unified memory bandwidth of 100 GB/s for the M2 processor.

An official CPU-specific FP32 computational peak was not established from the manufacturer's published specifications.

A third-party theoretical estimate of 112 GFLOP/s for single-performance-core NEON execution was included as an illustrative reference.

However, the measured matrix multiplication performance exceeded this estimate substantially. CPU-side matrix acceleration and optimized numerical libraries may explain the difference.

The precise computational backend was not independently verified using hardware counters.

Consequently, the NEON estimate was not treated as an absolute CPU performance ceiling.

Instead, the highest observed matrix multiplication performance was selected as an empirical compute reference.

| Reference | Value |
|---|---:|
| Empirical compute reference | 1162.058251 GFLOP/s |
| Empirical bandwidth reference | 64.128237 GB/s |
| Published unified memory bandwidth | 100 GB/s |

The empirical compute reference is derived from the tested workloads and should not be interpreted as an independently measured hardware peak.

### 7.7 Roofline Model

The roofline-style performance reference is defined as:

P(I) = min(P_compute, B_memory × I)

Where:

- P(I) represents the estimated performance reference.
- P_compute represents the empirical compute reference.
- B_memory represents the empirical memory bandwidth.
- I represents arithmetic intensity.

The ridge point is calculated as:

Ridge point = P_compute / B_memory

Ridge point = 1162.058251 / 64.128237

Ridge point = 18.120851 FLOP/byte

Workloads below this ridge point are classified as potentially memory-bound. Workloads above it are classified as potentially compute-bound under the selected simplified model.

### 7.8 Workload Classification

| Workload | Arithmetic intensity | GFLOP/s | Potential classification |
|---|---:|---:|---|
| Matrix multiplication 128 | 21.333 | 713.924 | Compute-bound |
| Matrix multiplication 256 | 42.667 | 1037.777 | Compute-bound |
| Matrix multiplication 512 | 85.333 | 1162.058 | Compute-bound |
| Matrix multiplication 1024 | 170.667 | 986.461 | Compute-bound |
| Matrix multiplication 2048 | 341.333 | 971.685 | Compute-bound |
| Element-wise addition | 0.083333 | 5.344 | Memory-bound |

All tested matrix multiplications have estimated arithmetic intensity above the empirical ridge point.

Vector addition has very low arithmetic intensity and is therefore classified as potentially memory-bound.

### 7.9 Visualization

![Matrix performance](results/task5_matrix_performance.png)

![Matrix latency](results/task5_matrix_latency.png)

![Effective memory bandwidth](results/task5_memory_bandwidth.png)

![Roofline analysis](results/task5_roofline.png)

### 7.10 Limitations

- The empirical compute reference is derived from the measured workloads.
- The published bandwidth is a shared SoC specification.
- The single-core NEON estimate is not an official computational peak.
- Matrix multiplication may use optimized CPU-side acceleration.
- Configured thread count does not prove internal library execution behavior.
- Actual memory traffic may differ from minimum algorithmic data movement.
- Cache behavior and scheduling effects were not independently measured.

### 7.11 Conclusion

The experiment illustrates the difference between computation-intensive matrix multiplication and memory-intensive element-wise operations.

The classifications are supported by a simplified empirical roofline analysis but should not be interpreted as definitive hardware-counter-based bottleneck identification.

---

## 8. Task 6 – Energy and Carbon Estimation (15 points)

### 8.1 Objective

The objective is to estimate the energy consumption and carbon emissions associated with training and inference using CodeCarbon.

### 8.2 Experimental Configuration

| Parameter | Training | Inference |
|---|---|---|
| Model | Newly initialized TeacherCNN | Pretrained TeacherCNN |
| Dataset | Fashion-MNIST training subset | Fixed Fashion-MNIST test sample |
| Processed samples | 10,000 | 50,000 |
| Epochs | 1 | Not applicable |
| Batch size | 64 | 1 |
| CPU threads | 1 | 1 |
| Precision | FP32 | FP32 |
| Tracking mode | Machine | Machine |
| Country | Poland | Poland |
| Power sampling interval | 1 second | 1 second |

The workload sizes were selected to allow multiple energy sampling intervals.

The training experiment used Adam optimization with a learning rate of 0.001 and cross-entropy loss.

The original pretrained model was not modified.

### 8.3 Estimation Methodology

CodeCarbon 3.3.3 was configured using OfflineEmissionsTracker.

The tracker used a CPU-load-based estimation method and a RAM power estimation model.

Estimated emissions were calculated using the relationship:

Carbon emissions = Energy consumption × Carbon intensity

The offline carbon intensity used by CodeCarbon was:

588.6 gCO2eq/kWh

Energy per processed sample was calculated as:

Energy per sample (J) = Energy (kWh) × 3,600,000 / Number of processed samples

### 8.4 Experimental Results

| Metric | Training | Inference |
|---|---:|---:|
| Processed samples | 10,000 | 50,000 |
| Workload duration (s) | 6.985166 | 16.639049 |
| Tracker duration (s) | 7.006297 | 16.640037 |
| Estimated energy (kWh) | 0.000056292 | 0.000136240 |
| Estimated energy (Wh) | 0.056292 | 0.136240 |
| Estimated emissions (kgCO2eq) | 0.000033134 | 0.000080191 |
| Estimated emissions (gCO2eq) | 0.033134 | 0.080191 |
| Energy per sample (J) | 0.020265 | 0.009809 |
| Emissions per sample (mgCO2eq) | 0.003313 | 0.001604 |
| Reported CPU power (W) | 23.813327 | 25.618988 |
| Reported RAM power (W) | 3.0 | 3.0 |

The training run achieved a training accuracy of 73.22% and a mean training loss of 0.727234.

These values describe the short training workload rather than the accuracy of the pretrained Lab 8 model.

### 8.5 Visualization

![Estimated energy comparison](results/task6_energy_comparison.png)

![Estimated carbon comparison](results/task6_carbon_comparison.png)

![Energy per sample](results/task6_energy_per_sample.png)

![Workload duration](results/task6_duration_comparison.png)

### 8.6 Discussion

Training required approximately 2.07 times more estimated energy per processed sample than inference.

Training includes forward propagation, loss computation, backpropagation, and parameter updates. Inference only requires forward propagation.

The total estimated inference energy was higher because the inference workload processed five times as many samples and ran for a longer period.

This illustrates why total deployment impact depends on both the energy cost per operation and the frequency of inference requests.

The training and inference batch sizes differ, so the observed energy-per-sample ratio cannot be attributed exclusively to backpropagation.

### 8.7 Tracking Warnings and Limitations

CodeCarbon reported that the Linux lscpu command was unavailable on macOS. It defaulted to one physical CPU package.

Direct CPU energy tracking was unavailable, and CodeCarbon used CPU-load-based power estimation instead.

RAM consumption was estimated using a power model.

No GPU was detected by CodeCarbon's tracking mechanism. The experiments intentionally used CPU execution.

Additional limitations include:

- No external electricity meter was used.
- Machine-level tracking may include unrelated system activity.
- The reported component power values are model-based estimates.
- Carbon intensity is an offline country-level reference rather than a live electricity-grid measurement.
- Training used a limited subset and only one epoch.
- Inference repeatedly processed the same image.
- Only one energy run was performed for each workload.
- Training and inference used different batch sizes and measurement boundaries.

The reported energy consumption should not be interpreted as an exact measurement of total laptop electricity usage.

### 8.8 Conclusion

CodeCarbon provided usable estimates of the energy and carbon costs associated with the selected training and inference workloads.

Training was more energy-intensive per processed sample, while the longer inference workload consumed more total estimated energy.

---

## 9. Task 7 – PyTorch versus ONNX Runtime (10 points)

### 9.1 Objective

The objective is to compare two inference runtimes under equivalent conditions and determine whether observed differences exceed run-to-run variability.

### 9.2 Experimental Configuration

| Parameter | PyTorch | ONNX Runtime |
|---|---|---|
| Model | TeacherCNN | Exported TeacherCNN |
| Model weights | Same | Same |
| Input sample index | 892 | 892 |
| Device | CPU | CPUExecutionProvider |
| Precision | FP32 | FP32 |
| Batch size | 1 | 1 |
| Configured intra-operation threads | 1 | 1 |
| Inter-operation threads | 1 | 1 |
| Warm-up iterations | 10 | 10 |
| Timed repetitions per round | 100 | 100 |
| Rounds | 5 | 5 |
| Total measurements | 500 | 500 |

ONNX Runtime graph optimization was enabled using ORT_ENABLE_ALL.

Both runtimes used the same preprocessed image and equivalent model weights.

Runtime execution order was randomized within each paired round using seed 42.

Model loading, input preprocessing, and input conversion were excluded from timed inference. Runtime API overhead remained included.

### 9.3 Numerical Validation

The ONNX model passed ONNX structural validation.

The output logits of both runtimes were compared before performance benchmarking.

| Metric | Result |
|---|---|
| Validation samples | 1 |
| Absolute error tolerance | 0.0001 |
| Maximum absolute error | 0.000002384186 |
| Mean absolute error | 0.000001347065 |
| PyTorch predicted class | 9 |
| ONNX predicted class | 9 |
| Prediction agreement | Passed |
| Numerical validation | Passed |

The maximum observed numerical difference was below the predefined tolerance.

This validation applies to the benchmark sample and does not establish numerical equivalence across the full dataset.

### 9.4 Performance Results

| Metric | PyTorch | ONNX Runtime |
|---|---:|---:|
| Measurements | 500 | 500 |
| p50 latency (ms) | 0.300230 | 0.290979 |
| p95 latency (ms) | 0.383144 | 0.343408 |
| p99 latency (ms) | 0.453339 | 0.402835 |
| Throughput (samples/s) | 3101.43 | 3286.41 |
| Round p50 standard deviation (ms) | 0.018454 | 0.014279 |
| Speedup relative to PyTorch | 1.000000x | 1.031791x |

ONNX Runtime demonstrated an observed median-latency speedup of approximately 1.0318x.

### 9.5 Paired Round Analysis

For each round, the difference was defined as:

d = PyTorch median latency − ONNX Runtime median latency

Positive differences favor ONNX Runtime.

| Round | PyTorch p50 (ms) | ONNX Runtime p50 (ms) | Difference (ms) |
|---:|---:|---:|---:|
| 1 | 0.321896 | 0.318438 | 0.003458 |
| 2 | 0.332313 | 0.311334 | 0.020979 |
| 3 | 0.296625 | 0.290104 | 0.006521 |
| 4 | 0.292792 | 0.288500 | 0.004292 |
| 5 | 0.293187 | 0.289126 | 0.004062 |

ONNX Runtime achieved a lower median latency in all five paired benchmark rounds.

### 9.6 Statistical Analysis

The mean paired difference was:

Mean difference = 0.007862200 ms

The standard deviation of paired differences was:

Standard deviation = 0.007423313 ms

The standard error was:

Standard error = Standard deviation / sqrt(5)

Standard error = 0.003319807 ms

An approximate two-sided 95% paired Student t confidence interval was calculated using four degrees of freedom.

Confidence interval = Mean difference ± t-critical × Standard error

The critical value was approximately 2.776445.

The resulting confidence interval was:

**[-0.001355061, 0.017079461] ms**

The mean difference slightly exceeded one standard deviation of the paired differences. However, this descriptive comparison alone is not sufficient to establish a statistically conclusive advantage.

The confidence interval includes zero.

Consequently, the observed runtime difference cannot be distinguished conclusively from run-to-run variability under this experimental design.

### 9.7 Visualization

![Runtime latency distribution](results/task7_latency_distribution.png)

![Runtime latency percentiles](results/task7_percentile_comparison.png)

![Run-to-run variation](results/task7_round_variation.png)

![Runtime throughput](results/task7_throughput_comparison.png)

![Round-level latency distribution](results/task7_round_boxplot.png)

### 9.8 Statistical Limitations

The analysis uses only five paired benchmark rounds.

The approximate Student t confidence interval assumes independent and approximately normally distributed paired differences.

Because the benchmark rounds share a process, temporal dependence may affect these assumptions.

The randomized execution order was also imbalanced: ONNX Runtime executed first in four of the five rounds.

The individual inference repetitions were not treated as independent statistical experiments.

Additional independent rounds, balanced runtime ordering, and multiple input samples would strengthen the comparison.

### 9.9 Conclusion

ONNX Runtime demonstrated a small observed performance advantage in this experiment.

However, the approximate 95% confidence interval includes zero.

The statistically appropriate conclusion is that the runtime difference remains inconclusive rather than establishing that ONNX Runtime is definitively faster.

---

## 10. Overall Experimental Results

| Experiment | Main result |
|---|---|
| Single-sample latency | p50 = 0.292354 ms |
| Tail latency | p99 = 0.335445 ms |
| Median cold-start latency | 0.708917 ms |
| Best observed batch size | 8 |
| Maximum observed batch throughput | 3470.67 samples/s |
| Best observed CPU thread count | 4 |
| Maximum thread speedup | 1.177889x |
| Empirical compute reference | 1162.058251 GFLOP/s |
| Effective vector-add bandwidth | 64.128237 GB/s |
| Empirical roofline ridge point | 18.120851 FLOP/byte |
| Estimated training energy per sample | 0.020265 J |
| Estimated inference energy per sample | 0.009809 J |
| Observed ONNX Runtime speedup | 1.031791x |
| Runtime statistical conclusion | Inconclusive |

### 10.1 Measurement Inventory

| Task | Timed measurements |
|---|---:|
| Task 2 – Latency | 500 |
| Task 3 – Throughput | 4000 |
| Task 4 – Thread scaling | 2000 |
| Task 5 – Roofline | 3000 |
| Task 7 – Runtime comparison | 1000 |
| **Total** | **10500** |

The total excludes warm-up measurements, model loading measurements, cold-start measurements, and the separately tracked training and inference energy workloads.

## 11. General Discussion

The experiments demonstrate that machine learning system performance cannot be predicted solely from the number of CPU cores or the size of a batch.

Increasing batch size improved throughput up to batch size 8 in the tested configuration. Larger batches did not exceed this throughput.

Increasing CPU thread count improved median latency up to four threads. Using all eight threads introduced a performance reduction.

The roofline experiment demonstrated that workloads with different arithmetic intensities require different optimization strategies.

Matrix multiplication may benefit from optimized computational kernels, whereas element-wise addition is more sensitive to data movement.

Energy estimation demonstrated the importance of considering both training costs and cumulative inference activity.

The runtime comparison further demonstrated that small performance differences must be interpreted relative to measurement variation.

## 12. Reproducibility and Limitations

The experimental scripts, dependency versions, model files, benchmark protocol, raw measurements, summary statistics, and visualizations are retained within the laboratory directory.

Random seed 42 was used consistently.

Nevertheless, exact performance reproduction is not guaranteed because of operating system scheduling, background activity, thermal conditions, CPU frequency changes, and library implementations.

The empirical roofline does not represent independently established hardware limits.

CodeCarbon results are estimates rather than direct measurements.

The runtime comparison has limited statistical power because only five paired rounds were evaluated.

These limitations are explicitly documented to avoid overstating the experimental findings.

## 13. Future Improvements

Future experiments could include:

- Additional independent benchmark sessions.
- Balanced execution order for runtime comparisons.
- Larger and more diverse inference input sets.
- Hardware performance counters for computational bottleneck analysis.
- Independently established computational peak references.
- External power measurements for validating energy estimates.
- Combined batch-size and CPU-thread optimization.
- Comparison across CPU, GPU, and edge deployment platforms.
- Additional benchmarking of compressed models from previous laboratories.

## 14. Final Conclusion

All seven laboratory tasks were implemented, and all six experimental scripts executed successfully.

The results demonstrate the importance of controlled benchmark protocols, latency percentiles, throughput scaling, CPU parallelism, arithmetic intensity, energy estimation, and statistically transparent performance comparisons.

The best observed settings were workload-dependent. Batch size 8 maximized throughput within the tested batch configurations, while four CPU threads minimized median single-sample latency within the tested thread configurations.

Roofline-style analysis identified matrix multiplication as potentially compute-bound and element-wise addition as potentially memory-bound.

CodeCarbon estimated different energy costs for training and inference, with appropriate limitations.

Although ONNX Runtime demonstrated a small observed latency advantage, the available evidence did not establish a statistically conclusive difference.

The laboratory therefore highlights that effective machine learning system optimization requires experimental evidence rather than theoretical assumptions alone.

## 15. References

1. Lab Manual – Lab 9: Benchmarking and Acceleration Concepts.
2. Vijay Janapa Reddi, Introduction to Machine Learning Systems: Principles and Practices of Engineering Artificially Intelligent Systems, Chapter 11, Sections 11.3 and 11.4.
3. Vijay Janapa Reddi, Introduction to Machine Learning Systems: Principles and Practices of Engineering Artificially Intelligent Systems, Chapter 12, Sections 12.4–12.9.
4. Vijay Janapa Reddi, Introduction to Machine Learning Systems: Principles and Practices of Engineering Artificially Intelligent Systems, Chapter 18, Section 18.3, including Section 18.3.4.
5. Apple, Apple unveils M2 with breakthrough performance and capabilities. https://www.apple.com/newsroom/2022/06/apple-unveils-m2-with-breakthrough-performance-and-capabilities/
6. Third-party Apple M2 GEMM benchmarks. https://github.com/ToExperienceMore/apple-m2-gemm-benchmarks
7. PyTorch Documentation. https://pytorch.org/docs/
8. ONNX Runtime Documentation. https://onnxruntime.ai/docs/
9. CodeCarbon Documentation. https://docs.codecarbon.io/

## Appendix A – Laboratory Completion Checklist

| Task | Required evidence | Status |
|---|---|---|
| Task 1 | Written benchmark protocol | Completed |
| Task 2 | p50, p95, p99, histogram, cold-start analysis | Completed |
| Task 3 | Throughput scaling plot and saturation analysis | Completed |
| Task 4 | CPU thread scaling and ideal speedup comparison | Completed |
| Task 5 | Matrix performance, bandwidth, hardware reference, roofline classification | Completed with documented CPU peak limitation |
| Task 6 | Training and inference energy and carbon estimates | Completed |
| Task 7 | Fair runtime comparison and variability analysis | Completed |

**Total allocated points in the laboratory manual: 115.**

The completion checklist describes the implemented work and does not represent an awarded grade.

## Appendix B – Experimental Files

| Task | Python script |
|---|---|
| Task 2 | latency_benchmark.py |
| Task 3 | throughput_benchmark.py |
| Task 4 | thread_scaling.py |
| Task 5 | roofline_analysis.py |
| Task 6 | energy_benchmark.py |
| Task 7 | runtime_comparison.py |

All raw experimental data, summary files, and generated figures are available in the results directory.

**End of Report**