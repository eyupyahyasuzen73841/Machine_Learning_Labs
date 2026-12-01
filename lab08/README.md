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
│   │   └── food_baseline.pt
│   ├── data/ (local only)
│   ├── results/
│   ├── download_dataset.py
│   ├── validate_dataset.py
│   ├── clean_dataset.py
│   ├── data_pipeline.py
│   ├── model.py
│   ├── train_baseline.py
│   ├── evaluate_baseline.py
│   ├── requirements.txt
│   ├── metrics.json
│   └── .gitignore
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

Run the individual project from the lab08 directory:

```bash
cd individual_project
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

export SSL_CERT_FILE="$(python -m certifi)"

python download_dataset.py
python validate_dataset.py
python clean_dataset.py
python data_pipeline.py
python model.py
python train_baseline.py
python evaluate_baseline.py
```

The TurkishFoods-25 dataset is downloaded
automatically through Hugging Face.

The original and cleaned datasets are stored
locally and excluded from GitHub.

Dataset source:
https://huggingface.co/datasets/yunusserhat/TurkishFoods-25

---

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

### AI-Based Traditional Turkish Food Recognition

**Application Name:** Anatolia AI

The objective of this project is to develop an AI
application that recognizes traditional Turkish
dishes from images and introduces Turkish food
culture to other people.

The individual project is separate from the
Fashion-MNIST experiments in Tasks 1–5.

### Dataset

The TurkishFoods-25 dataset contains 11,461
images representing 25 traditional Turkish
food categories.

Dataset source:
[TurkishFoods-25](https://huggingface.co/datasets/yunusserhat/TurkishFoods-25)

| Dataset Split | Original | Cleaned |
|---|---:|---:|
| Training | 9,168 | 9,078 |
| Validation | 1,146 | 1,143 |
| Test | 1,147 | 1,144 |
| Total | 11,461 | 11,365 |

### Data Pipeline

- Dataset download and local storage
- Image and label validation
- Class distribution analysis
- Exact duplicate detection
- Cross-split duplicate removal
- Conflicting label removal
- RGB image conversion
- 224 × 224 image preprocessing
- ImageNet normalization
- Training-only data augmentation

The validation process identified 90 exact
duplicate groups, including 23 cross-split
duplicate groups and 5 conflicting label groups.

A total of 96 images were removed while
preserving all 25 food categories.

The original dataset was preserved.

### Baseline Model

The baseline model uses MobileNetV3-Small with
pretrained ImageNet weights and transfer learning.

| Configuration | Value |
|---|---|
| Architecture | MobileNetV3-Small |
| Framework | PyTorch |
| Input size | 3 × 224 × 224 |
| Output classes | 25 |
| Parameters | 1,543,481 |
| Precision | FP32 |
| Optimizer | Adam |
| Loss function | Cross-Entropy |
| Epochs | 10 |
| Batch size | 32 |
| Backbone learning rate | 0.0001 |
| Classifier learning rate | 0.001 |
| Training device | Apple MPS |
| Random seed | 42 |

The best checkpoint was selected using
validation accuracy without using the test
set for model selection.

### Baseline Results

| Metric | Result |
|---|---:|
| Training accuracy | 95.32% |
| Validation accuracy | 85.83% |
| Test accuracy | 84.27% |
| Top-3 test accuracy | 95.28% |
| Macro F1-score | 0.8401 |
| Macro precision | 0.8535 |
| Macro recall | 0.8336 |
| Correct predictions | 964 / 1,144 |
| Incorrect predictions | 180 |
| Model size | 6.2973 MB |
| Training time | 606.34 seconds |
| Mean CPU latency | 43.3891 ms |
| Median CPU latency | 40.8346 ms |
| P95 CPU latency | 53.4221 ms |
| P99 CPU latency | 84.2363 ms |

CPU inference latency was measured using four
CPU threads, batch size 1, 30 warmup runs and
200 timed runs on a preprocessed image.

Preprocessing and application overhead are
excluded from the latency measurements.

### Success Criteria

| Requirement | Target | Result | Status |
|---|---:|---:|---|
| Test accuracy | >= 85% | 84.27% | Not met |
| Baseline model size | <= 10 MB | 6.30 MB | Met |
| CPU mean latency | <= 100 ms | 43.39 ms | Met |
| Optimized model size | <= 5 MB | Pending | Pending |
| Macro F1-score | Reported | 0.8401 | Met |

The baseline achieved the model size and
inference latency targets. Test accuracy was
0.73 percentage points below the proposed target.

### Experimental Evidence

#### Class Distribution

![Class Distribution](individual_project/results/class_distribution.png)

#### Training Accuracy

![Training Accuracy](individual_project/results/training_accuracy.png)

#### Training Loss

![Training Loss](individual_project/results/training_loss.png)

#### Confusion Matrix

![Confusion Matrix](individual_project/results/confusion_matrix.png)

#### CPU Inference Latency

![Inference Latency](individual_project/results/inference_latency.png)

### Reproduction

Run the following commands from the
`lab08/individual_project` directory:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

export SSL_CERT_FILE="$(python -m certifi)"

python download_dataset.py
python validate_dataset.py
python clean_dataset.py
python data_pipeline.py
python model.py
python train_baseline.py
python evaluate_baseline.py
```

### Project Deliverables

- [Dataset information](individual_project/results/dataset_info.json)
- [Data validation](individual_project/results/data_validation.json)
- [Cleaning report](individual_project/results/cleaning_report.json)
- [Training history](individual_project/results/training_history.csv)
- [Training summary](individual_project/results/training_summary.json)
- [Baseline model](individual_project/checkpoints/food_baseline.pt)
- [Evaluation metrics](individual_project/metrics.json)
- [Classification report](individual_project/results/classification_report.csv)
- [Test predictions](individual_project/results/test_predictions.csv)
- [CPU benchmark](individual_project/results/baseline_benchmark.csv)

### Future Work

- Improve generalization and validation performance
- Apply INT8 quantization
- Export the model to ONNX
- Compare FP32 and INT8 performance
- Develop the Anatolia AI Streamlit application
- Provide food ingredients, recipes and cultural information

The baseline milestone has been completed.
Model optimization and application development
remain in progress.

---

## Limitations

- Quantization does not necessarily improve CPU inference latency.
- Dynamic quantization only quantizes the linear layers in this experiment.
- QNNPACK generated a warning regarding reduce_range behavior.
- The quantization and ONNX export APIs used generated deprecation warnings.
- Latency measurements depend on hardware, runtime, and system conditions.
- TinyML deployment was not validated on a physical microcontroller.
- The individual project recognizes only 25 Turkish food categories. Generalization to independently collected food images has not yet been established.
- The baseline test accuracy was slightly below the proposed 85% target.
- Exact duplicate removal does not guarantee the removal of visually similar images.
- Individual project latency measures model inference only and excludes preprocessing.

## Conclusion

This laboratory demonstrates that numerical precision optimization can significantly reduce model storage requirements while preserving predictive performance. Combining structural model compression and quantization provides additional deployment opportunities.

The individual project milestone includes a reproducible image preprocessing pipeline, a trained FP32 MobileNetV3-Small classification model, and measured baseline performance metrics.

The model achieved 84.27% test accuracy, 95.28% Top-3 accuracy, a macro F1-score of 0.8401, a model size of 6.30 MB, and a mean CPU inference latency of 43.39 ms.

The baseline milestone has been completed. INT8 quantization, ONNX export, and Streamlit application development remain planned.

## References

- Vijay Janapa Reddi, Introduction to Machine Learning Systems, Chapter 10.
- Machine Learning Laboratory Manual, Lab 8.
- PyTorch Documentation: https://docs.pytorch.org/
- ONNX Documentation: https://onnx.ai/
- ONNX Runtime Documentation: https://onnxruntime.ai/
- Fashion-MNIST Dataset.
- TurkishFoods-25 Dataset: https://huggingface.co/datasets/yunusserhat/TurkishFoods-25