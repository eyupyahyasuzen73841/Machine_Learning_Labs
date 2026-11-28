# Lab 8 – Quantization and Model Export for Deployment

## Student Information

- **Student:** Eyüp Yahya Süzen
- **Student ID:** 73841
- **University:** Vistula University
- **Course:** Machine Learning [CII5SE039CI]
- **Group:** 01
- **Laboratory:** Lab 8

## Overview

This laboratory investigates numerical precision optimization, post-training quantization, ONNX model export, and deployment-oriented model optimization.

The pretrained baseline, structured-pruned, and distilled CNN models from Lab 7 are reused to evaluate the trade-offs between accuracy, model size, and inference latency.

## Objectives

- Implement manual symmetric quantization at 8, 4, and 2 bits.
- Compare per-tensor and per-channel quantization errors.
- Apply dynamic and static post-training quantization.
- Calibrate static quantization using 500 training images.
- Export and validate a model in ONNX format.
- Combine pruning and knowledge distillation with quantization.
- Evaluate deployment trade-offs across Cloud, Edge, Mobile, and TinyML.
- Develop an individual project data pipeline and trained baseline model.

## Environment

| Component | Configuration |
|---|---|
| Operating System | macOS ARM64 |
| Python | 3.11 |
| PyTorch | 2.15.0 |
| torchvision | 0.29.2 |
| ONNX | 1.23.2 |
| ONNX Runtime | 1.32.0 |
| Quantization Backend | QNNPACK |
| Device | Apple Silicon CPU |
| CPU Threads | 1 |
| Random Seed | 42 |

## Dataset

The CNN experiments use Fashion-MNIST:

- Training samples: 60,000
- Test samples: 10,000
- Image dimensions: 28 × 28
- Number of classes: 10
- Static quantization calibration samples: 500

## Repository Structure

```text
lab08/
├── checkpoints/
├── exports/
│   └── teacher_baseline.onnx
├── results/
├── individual_project/
│   ├── checkpoints/
│   │   └── fuel_baseline.pt
│   ├── data/
│   │   ├── raw/
│   │   └── processed/
│   ├── results/
│   ├── data_pipeline.py
│   ├── train_baseline.py
│   └── metrics.json
├── model.py
├── train.py
├── structured_pruning.py
├── manual_quantization.py
├── dynamic_quantization.py
├── static_quantization.py
├── onnx_export.py
├── combined_optimization.py
├── requirements.txt
├── report.md
├── .gitignore
└── README.md
```

## Installation

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The quantization experiments were executed using the QNNPACK backend. Other hardware platforms may require backend configuration changes.

## Running the Experiments

Run the following commands from the lab08 directory:

```bash
python manual_quantization.py
python dynamic_quantization.py
python static_quantization.py
python onnx_export.py
python combined_optimization.py
```

Run the individual project:

```bash
python individual_project/data_pipeline.py
python individual_project/train_baseline.py
```

The individual project requires the Fuel Consumption Ratings CSV dataset at:

```text
individual_project/data/raw/fuel_consumption.csv
```

## Task 1 – Manual Quantization

Symmetric quantization was applied to the first convolutional weight tensor using per-tensor and per-channel scaling.

| Bit Width | Per-Tensor MSE | Per-Channel MSE |
|---|---:|---:|
| 8-bit | 1.438677e-06 | 7.259202e-07 |
| 4-bit | 4.345709e-04 | 2.256709e-04 |
| 2-bit | 2.722775e-02 | 1.514446e-02 |

Per-channel quantization achieved lower reconstruction error at every tested bit width. The 4-bit and 2-bit experiments simulate reduced numerical precision rather than native low-bit execution.

![Quantization Error](results/task1_mse_comparison.png)

## Task 2 – Dynamic Quantization

Dynamic INT8 quantization was applied to the linear layers of the baseline CNN.

| Metric | FP32 | Dynamic INT8 |
|---|---:|---:|
| Accuracy | 92.40% | 92.40% |
| Size (MiB) | 3.8092 | 1.2223 |
| Latency (ms) | 0.3100 | 0.4056 |

Dynamic quantization reduced model size by 67.91% without reducing classification accuracy. However, inference latency increased on the tested CPU backend.

![Dynamic Quantization](results/task2_size_comparison.png)

## Task 3 – Static Quantization

Static quantization was performed using module fusion and calibration with 500 randomly selected Fashion-MNIST training images.

| Metric | FP32 | Static INT8 |
|---|---:|---:|
| Accuracy | 92.40% | 92.31% |
| Size (MiB) | 3.8092 | 0.9600 |
| Latency (ms) | 0.2896 | 0.4528 |

The static model achieved a 74.80% size reduction with an accuracy decrease of only 0.09 percentage points.

![Static Quantization](results/task3_size_comparison.png)

## Task 4 – ONNX Export and Validation

The FP32 baseline model was exported to ONNX using opset version 17.

| Metric | Result |
|---|---:|
| Test Images | 10,000 |
| Compared Output Values | 100,000 |
| Maximum Absolute Error | 4.863739e-05 |
| Required Tolerance | 1.0e-04 |
| Outputs Outside Tolerance | 0 |
| Prediction Agreement | 100% |
| ONNX Accuracy | 92.40% |
| ONNX Median Latency | 0.2889 ms |
| Numerical Validation | Passed |

![ONNX Validation](results/task4_numerical_validation.png)

## Task 5 – Combined Model Optimization

Seven model variants were evaluated under the same benchmark conditions.

| Model | Accuracy | Size (MiB) | Latency (ms) | Speedup |
|---|---:|---:|---:|---:|
| Baseline | 92.40% | 3.8092 | 0.2901 | 1.00x |
| Pruned | 92.11% | 1.8219 | 0.1645 | 1.76x |
| Distilled | 90.17% | 0.3834 | 0.1216 | 2.38x |
| Dynamic Quant | 92.40% | 1.2225 | 0.4131 | 0.70x |
| Static Quant | 92.31% | 0.9602 | 0.4408 | 0.66x |
| Pruned + Quant | 92.10% | 0.4630 | 0.2376 | 1.22x |
| Distilled + Quant | 90.29% | 0.1020 | 0.1341 | 2.16x |

The distilled model achieved the lowest measured latency, while the distilled and quantized model achieved the highest compression ratio of 37.33x.

![Accuracy vs Latency](results/task5_accuracy_vs_latency.png)

![Accuracy vs Model Size](results/task5_accuracy_vs_size.png)

### Deployment Recommendations

| Platform | Recommended Model |
|---|---|
| Cloud | FP32 Baseline |
| Edge | Structured-Pruned Model |
| Mobile | Pruned + Static INT8 |
| TinyML | Distilled + Static INT8 candidate |

These recommendations are based on local CPU measurements. Actual deployment requires platform-specific runtime, memory, and operator compatibility validation.

## Task 6 – Individual Project

### AI-Based Vehicle Fuel Consumption Prediction

The individual project predicts combined vehicle fuel consumption in litres per 100 kilometres using a Multi-Layer Perceptron regression model.

### Data Pipeline

- Dataset: Canadian Fuel Consumption Ratings
- Total records: 10,060
- Training samples: 7,042
- Validation samples: 1,509
- Test samples: 1,509
- Processed input features: 1,988
- Numerical preprocessing: median imputation and standardization
- Categorical preprocessing: imputation and one-hot encoding
- Preprocessing fitted exclusively on training data
- Direct target-derived features excluded to reduce data leakage

### Baseline Model

Architecture:

```text
1988 → 128 → 64 → 32 → 1
```

The model uses ReLU activation, Adam optimization, MSE loss, and early stopping based on validation performance.

| Metric | Test Result | Target |
|---|---:|---:|
| MAE (L/100 km) | 0.3208 | ≤ 1.00 |
| RMSE (L/100 km) | 0.5123 | — |
| R² | 0.9670 | ≥ 0.90 |
| Model Size (MB) | 1.0637 | ≤ 5.00 |
| Median Model Latency (ms) | 0.0283 | ≤ 50.00 |

All four baseline performance targets were achieved under the measured experimental conditions.

The baseline contains 264,961 parameters. Training stopped at epoch 41, and the best validation checkpoint was obtained at epoch 26.

![Training Curves](individual_project/results/training_loss.png)

![Actual vs Predicted](individual_project/results/actual_vs_predicted.png)

Detailed project metrics are available in [metrics.json](individual_project/metrics.json).

## Limitations

- Quantization does not necessarily improve CPU inference latency.
- Dynamic quantization only quantizes the linear layers in this experiment.
- QNNPACK generated a warning regarding reduce_range behavior.
- The quantization and ONNX export APIs used generated deprecation warnings.
- Latency measurements depend on hardware, runtime, and system conditions.
- TinyML deployment was not validated on a physical microcontroller.
- The fuel consumption model uses a random data split, so generalization to entirely unseen vehicle models and future model years has not been established.
- Individual project latency measures model inference only and excludes preprocessing.

## Conclusion

This laboratory demonstrates that numerical precision optimization can significantly reduce model storage requirements while preserving predictive performance. Combining structural model compression and quantization provides additional deployment opportunities.

The individual project milestone includes a reproducible data pipeline, a trained FP32 regression model, validation evidence, and measured baseline performance metrics.

## References

- Vijay Janapa Reddi, Introduction to Machine Learning Systems, Chapter 10.
- Machine Learning Laboratory Manual, Lab 8.
- PyTorch Documentation: https://docs.pytorch.org/
- ONNX Documentation: https://onnx.ai/
- ONNX Runtime Documentation: https://onnxruntime.ai/
- Fashion-MNIST Dataset.
- Natural Resources Canada, Fuel Consumption Ratings.