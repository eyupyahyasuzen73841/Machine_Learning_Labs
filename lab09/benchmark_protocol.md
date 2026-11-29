# Lab 9 – Benchmark Protocol

**Student:** Eyüp Yahya Süzen  
**Student ID:** 73841  
**Course:** Machine Learning [CII5SE039CI]  
**Group:** 01  
**Topic:** Benchmarking and Acceleration Concepts

## 1. Objective

The objective of this laboratory is to evaluate machine learning inference performance using a controlled, reproducible, and statistically transparent benchmark protocol.

## 2. Hardware Environment

| Component | Specification |
|---|---|
| Processor | Apple M2 |
| Architecture | ARM64 |
| Physical CPU cores | 8 |
| Logical CPU cores | 8 |
| Memory | 8 GiB |
| Operating system | macOS 26.6.2 |
| Execution device | CPU |

## 3. Software Environment

| Software | Version |
|---|---|
| Python | 3.11 |
| PyTorch | 2.15.0 |
| Torchvision | 0.29.2 |
| ONNX | 1.23.2 |
| ONNX Runtime | 1.32.0 |
| NumPy | 2.4.6 |
| Pandas | 3.1.1 |
| Matplotlib | 3.11.2 |
| CodeCarbon | 3.3.3 |

## 4. Workload

The benchmark uses the pretrained Fashion-MNIST teacher CNN from Lab 8.

- Dataset: Fashion-MNIST
- Input shape: 1 × 28 × 28
- Number of classes: 10
- Model precision: FP32
- Default batch size: 1
- Default CPU thread count: 1
- PyTorch checkpoint: checkpoints/teacher_baseline.pt
- ONNX model: exports/teacher_baseline.onnx

The same normalized input samples and model weights will be used for both inference runtimes.

## 5. Benchmark Configuration

| Parameter | Value |
|---|---|
| Random seed | 42 |
| Warm-up iterations | 10 |
| Measured repetitions per round | 100 |
| Independent benchmark rounds | 5 |
| Timing function | time.perf_counter_ns() |
| Batch sizes | 1, 2, 4, 8, 16, 32, 64, 128 |
| CPU thread counts | 1, 2, 4, 8 |
| Matrix sizes | 128, 256, 512, 1024, 2048 |

The maximum available CPU thread count is eight. Duplicate thread configurations will not be measured twice.

## 6. Controlled Conditions

Before collecting measurements:

- Connect the laptop to its charger.
- Disable Low Power Mode.
- Close unnecessary background applications.
- Use CPU execution for both runtimes.
- Use identical FP32 input data.
- Set random seeds to 42.
- Prepare input tensors outside the timed region.
- Set the model to evaluation mode.
- Disable gradient computation during inference.
- Exclude dataset loading, preprocessing and model loading from steady-state inference measurements.
- Keep the testing environment consistent.
- Record any deviations from these conditions.

## 7. Latency Measurement

The first inference in a fresh process will be recorded separately to investigate cold-start effects.

After the first inference, 10 warm-up iterations will be performed before collecting 100 timed measurements.

The following metrics will be reported:

- Mean latency
- Standard deviation
- Minimum and maximum latency
- p50 latency
- p95 latency
- p99 latency
- Cold-start latency

A histogram will illustrate the latency distribution.

Cold-start latency refers to the first inference after model initialization. Model loading time will be reported separately where measured.

## 8. Throughput Scaling

Throughput will be evaluated using batch sizes from 1 to 128.

Throughput will be calculated as:

Throughput = Total processed samples / Total measured inference time

The results will be reported in samples per second.

A throughput scaling plot will identify where increasing the batch size provides diminishing performance improvements.

## 9. CPU Thread Scaling

Inference performance will be measured with 1, 2, 4 and 8 CPU threads using a fixed batch size of 1.

Speedup will be calculated as:

Speedup = Single-thread median latency / Multi-thread median latency

Measured speedup will be compared with ideal linear speedup.

Apple M2 contains heterogeneous CPU cores. Therefore, perfect linear scaling is not expected.

## 10. Roofline-Style Analysis

FP32 matrix multiplication will be measured for square matrices of sizes 128, 256, 512, 1024 and 2048.

Achieved computational performance will be estimated as:

FLOP/s = 2 × n³ / Execution time in seconds

Element-wise addition will be used to estimate effective memory bandwidth.

Memory bandwidth = 3 × 4 × N / Execution time in seconds

Arithmetic intensity will be expressed in FLOP/byte.

Published hardware specifications will be investigated before interpreting the results. If an official CPU FP32 peak is unavailable, a clearly documented theoretical estimate or empirical reference will be used.

GPU peak performance will not be substituted for CPU peak performance.

Workloads will be classified as potentially compute-bound or memory-bound using arithmetic intensity, measured performance and the selected hardware reference.

## 11. Energy and Carbon Estimation

CodeCarbon will estimate energy consumption and carbon emissions for one training run and one inference run.

The following information will be recorded:

- Workload duration
- Number of processed samples
- Energy consumption in kWh
- Estimated carbon emissions in kgCO2eq
- Hardware monitoring method
- Regional carbon intensity assumptions

Training and inference workloads will be documented separately.

CodeCarbon results will be treated as estimates rather than direct measurements from an external power meter.

## 12. PyTorch versus ONNX Runtime

Both runtimes will use:

- Identical model weights and input samples
- FP32 precision
- CPU execution
- Batch size of 1
- One CPU computation thread
- Ten warm-up iterations
- One hundred measured repetitions per round
- Five benchmark rounds

Runtime execution order will be randomized using seed 42 to reduce systematic ordering bias.

Numerical agreement between both runtimes will be checked outside the timed region.

The comparison will report latency percentiles, throughput, round-level variation and speedup.

A runtime will not be declared faster solely because of a small difference in a single measurement. Differences will be interpreted relative to run-to-run variation.

## 13. Reproducibility

All benchmark scripts, raw measurements, summary tables and plots will be saved.

Hardware information, software versions, benchmark parameters and model identifiers will be documented.

No measured results will be inserted into this protocol before the experiments are performed.

## 14. Limitations

- Operating system scheduling may introduce timing variation.
- CPU temperature and frequency may change during experiments.
- Apple Silicon uses heterogeneous performance and efficiency cores.
- Cache effects may influence memory bandwidth measurements.
- Effective memory bandwidth is not necessarily DRAM bandwidth.
- CodeCarbon provides estimated rather than directly measured emissions.
- Results are specific to the tested hardware and software environment.

## 15. References

- Lab Manual – Lab 9: Benchmarking and Acceleration Concepts.
- Vijay Janapa Reddi, Introduction to Machine Learning Systems: Principles and Practices of Engineering Artificially Intelligent Systems, Chapters 11, 12 and 18.

**Protocol status:** Defined before benchmark measurements.