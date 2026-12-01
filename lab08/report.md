# Lab 8 – Quantization and Model Export for Deployment

## Laboratory Report

**Student Name:** Eyüp Yahya Süzen  
**Student ID:** 73841  
**University:** Vistula University  
**Course:** Machine Learning [CII5SE039CI]  
**Group:** 01  
**Laboratory Session:** 24 November 2026

---

## 1. Introduction

The objective of this laboratory is to investigate numerical precision optimization and deployment-oriented machine learning techniques.

The experiments examine manual quantization, dynamic post-training quantization, static post-training quantization, ONNX model export, and the combination of quantization with structured pruning and knowledge distillation.

The pretrained CNN models developed during Lab 7 are reused. The main objective is to understand the relationship between predictive accuracy, numerical precision, model storage requirements, and inference latency.

Additionally, an individual project milestone is implemented through a reproducible image preprocessing pipeline, a trained MobileNetV3-Small food classification model, and recorded evaluation metrics.

## 2. Experimental Environment

All experiments were performed on an Apple Silicon computer using CPU execution.

| Component | Configuration |
|---|---|
| Operating System | macOS 26.6.2 ARM64 |
| Python | 3.11 |
| PyTorch | 2.15.0 |
| torchvision | 0.29.2 |
| NumPy | 2.4.6 |
| pandas | 3.1.1 |
| Matplotlib | 3.11.2 |
| ONNX | 1.23.2 |
| ONNX Runtime | 1.32.0 |
| scikit-learn | 1.9.1 |
| Quantization Backend | QNNPACK |
| CPU Threads | 1 |
| Random Seed | 42 |

### 2.1 Dataset

Fashion-MNIST was used for the classification experiments.

| Property | Value |
|---|---:|
| Training samples | 60,000 |
| Test samples | 10,000 |
| Image height | 28 |
| Image width | 28 |
| Input channels | 1 |
| Number of classes | 10 |
| Calibration samples | 500 |

Images were converted into tensors and normalized using a mean and standard deviation of 0.5.

### 2.2 Pretrained Models

Three pretrained models were imported from Lab 7.

| Model | Parameters | Test Accuracy |
|---|---:|---:|
| Teacher CNN | 997,434 | 92.40% |
| Structured-pruned CNN | 476,474 | 92.11% |
| Distilled Student CNN | 99,550 | 90.17% |

The structured-pruned model uses a 50% convolutional filter reduction. The student model was previously trained using knowledge distillation.

### 2.3 Benchmarking Methodology

Inference latency was measured using the following configuration:

- CPU execution.
- One CPU thread.
- Batch size of one.
- 50 warm-up iterations.
- 300 measured inference iterations per round.
- Three benchmark rounds.
- Mean, median, and 95th percentile latency measurements.

The final reported median latency is the median of the three round-level median measurements.

Model storage size was calculated using serialized checkpoint file sizes.

Speedup was calculated by dividing the baseline latency by the optimized model latency.

Compression ratio was calculated by dividing the baseline file size by the optimized model file size.

---

## 3. Task 1 – Manual Quantization

### 3.1 Objective

The objective is to investigate how numerical precision affects weight reconstruction error and to compare per-tensor and per-channel scaling.

### 3.2 Methodology

The first convolutional weight tensor of the pretrained teacher model was selected.

| Property | Value |
|---|---|
| Tensor name | features.0.weight |
| Tensor shape | [32, 1, 3, 3] |
| Number of weights | 288 |
| Minimum weight | -0.52198118 |
| Maximum weight | 0.52534264 |

Symmetric quantization was implemented manually at 8, 4, and 2 bits.

The zero-point was fixed at zero.

The maximum integer magnitude was calculated as:

qmax = 2^(b - 1) - 1

The minimum integer value was defined as:

qmin = -qmax

The scaling factor was calculated as:

scale = max(abs(W)) / qmax

Quantized weights were obtained by rounding the scaled floating-point weights and clipping them to the selected integer range.

Reconstructed weights were obtained by multiplying the quantized values by the scaling factor.

Per-tensor quantization uses one scaling factor for the entire tensor. Per-channel quantization calculates an independent scaling factor for each output channel.

### 3.3 Experimental Results

| Bit Width | Method | MSE | MAE | Maximum Error |
|---|---|---:|---:|---:|
| 8 | Per-tensor | 1.438677e-06 | 0.001039 | 0.002068 |
| 8 | Per-channel | 7.259202e-07 | 0.000679 | 0.002028 |
| 4 | Per-tensor | 4.345709e-04 | 0.018021 | 0.037336 |
| 4 | Per-channel | 2.256709e-04 | 0.012091 | 0.036953 |
| 2 | Per-tensor | 2.722775e-02 | 0.150190 | 0.260871 |
| 2 | Per-channel | 1.514446e-02 | 0.102449 | 0.260252 |

![Quantization MSE](results/task1_mse_comparison.png)

![Weight Distributions](results/task1_weight_distributions.png)

### 3.4 Analysis

The experimental results demonstrate that reducing numerical precision increases reconstruction error.

The 8-bit representation preserves the original weights with minimal error. The 4-bit representation produces larger rounding errors, while the 2-bit representation introduces substantial information loss.

Per-channel quantization performs better than per-tensor quantization at every tested precision because individual channels can use scaling factors adapted to their weight distributions.

The symmetric 2-bit configuration uses three integer levels: -1, 0, and 1.

The 4-bit and 2-bit experiments simulate quantization and reconstruction. They do not represent native packed low-bit inference or measured runtime acceleration.

### 3.5 Generated Evidence

- results/task1_quantization_results.csv
- results/task1_weight_examples.csv
- results/task1_mse_comparison.png
- results/task1_weight_distributions.png

---

## 4. Task 2 – Dynamic Post-Training Quantization

### 4.1 Objective

The objective is to apply dynamic INT8 quantization to a pretrained CNN and evaluate its effect on accuracy, model size, and inference latency.

### 4.2 Methodology

PyTorch dynamic quantization was applied to the two linear layers of the teacher model.

The quantized layers were:

- classifier.1
- classifier.3

The convolutional layers remained in FP32 precision. Consequently, the resulting model uses mixed FP32 and INT8 precision.

The model was evaluated using all 10,000 Fashion-MNIST test images.

The quantized checkpoint was saved and reloaded. Output equivalence between the original quantized model and the restored model was successfully verified.

### 4.3 Experimental Results

| Metric | Baseline FP32 | Dynamic INT8 |
|---|---:|---:|
| Test Accuracy | 92.40% | 92.40% |
| Model Size (MiB) | 3.809178 | 1.222318 |
| Median Latency (ms) | 0.310022 | 0.405625 |
| Compression Ratio | 1.0000x | 3.1164x |
| Size Reduction | 0.00% | 67.91% |
| Speedup | 1.0000x | 0.7643x |
| Accuracy Change | 0.00 pp | 0.00 pp |

![Dynamic Quantization Accuracy](results/task2_accuracy_comparison.png)

![Dynamic Quantization Size](results/task2_size_comparison.png)

![Dynamic Quantization Latency](results/task2_latency_comparison.png)

### 4.4 Analysis

Dynamic quantization significantly reduced the model storage requirements without reducing test accuracy.

The primary reason for the storage reduction is that the fully connected layers contain a large proportion of the teacher model parameters.

However, dynamic quantization did not improve inference latency on the tested hardware.

Potential explanations include activation quantization overhead, backend-specific kernel performance, and the continued execution of convolutional layers using FP32 precision.

The QNNPACK backend also generated a warning concerning reduce_range behavior.

These results demonstrate that lower numerical precision does not automatically guarantee faster inference.

---

## 5. Task 3 – Static Post-Training Quantization

### 5.1 Objective

The objective is to quantize both convolutional and linear layers using representative calibration data.

### 5.2 Methodology

The pretrained teacher model was modified to include QuantStub and DeQuantStub modules.

Convolution and ReLU layers were fused. The first linear layer was also fused with its following ReLU activation.

The model was prepared using the default QNNPACK quantization configuration.

A calibration subset containing 500 randomly selected training images was generated using seed 42.

No test images were used for calibration.

### 5.3 Calibration Distribution

| Class | Number of Images |
|---|---:|
| 0 | 57 |
| 1 | 52 |
| 2 | 59 |
| 3 | 46 |
| 4 | 56 |
| 5 | 48 |
| 6 | 52 |
| 7 | 45 |
| 8 | 37 |
| 9 | 48 |
| Total | 500 |

![Calibration Distribution](results/task3_calibration_distribution.png)

All ten Fashion-MNIST classes were represented in the calibration subset.

Calibration was used to estimate activation ranges and determine quantization parameters before converting the prepared model to its static quantized representation.

Three convolutional layers and two linear layers were successfully quantized.

### 5.4 Experimental Results

| Metric | Baseline FP32 | Static INT8 |
|---|---:|---:|
| Test Accuracy | 92.40% | 92.31% |
| Model Size (MiB) | 3.809178 | 0.959977 |
| Median Latency (ms) | 0.289604 | 0.452791 |
| Compression Ratio | 1.0000x | 3.9680x |
| Size Reduction | 0.00% | 74.80% |
| Speedup | 1.0000x | 0.6396x |
| Accuracy Change | 0.00 pp | -0.09 pp |

![Static Quantization Accuracy](results/task3_accuracy_comparison.png)

![Static Quantization Size](results/task3_size_comparison.png)

![Static Quantization Latency](results/task3_latency_comparison.png)

### 5.5 Analysis

Static quantization achieved a greater storage reduction than dynamic quantization because both convolutional and linear weights were quantized.

Classification accuracy decreased by only 0.09 percentage points.

Despite the considerable reduction in storage size, static quantization increased measured inference latency on the tested Apple Silicon CPU.

Possible explanations include quantized kernel overhead, tensor representation conversions, and differences between optimized FP32 and INT8 execution paths.

The experiment confirms that quantization benefits depend on hardware architecture and runtime implementation.

Static quantization is therefore particularly attractive for storage-constrained deployment, but latency benefits must be verified on the intended hardware.

---

## 6. Task 4 – ONNX Export and Validation

### 6.1 Objective

The objective is to export the pretrained FP32 CNN into an interoperable model format and verify numerical agreement between PyTorch and ONNX Runtime.

### 6.2 Methodology

The teacher model was exported using torch.onnx.export with ONNX opset version 17.

The exported file was saved as:

exports/teacher_baseline.onnx

Dynamic batch dimensions were enabled.

The ONNX checker was used to validate the exported graph.

ONNX Runtime was configured using CPUExecutionProvider with one intra-operation thread and one inter-operation thread.

Numerical validation was performed using all 10,000 Fashion-MNIST test images.

The maximum permitted absolute difference between PyTorch and ONNX outputs was 0.0001.

### 6.3 Numerical Validation Results

| Metric | Result |
|---|---:|
| Test Images | 10,000 |
| Compared Output Values | 100,000 |
| Maximum Absolute Error | 4.863739e-05 |
| Mean Absolute Error | 4.355098e-06 |
| Mean Squared Error | 3.485721e-11 |
| Allowed Tolerance | 1.000000e-04 |
| Outputs Outside Tolerance | 0 |
| Prediction Agreement | 100% |
| Validation Result | Passed |

![ONNX Numerical Validation](results/task4_numerical_validation.png)

All compared output values were within the permitted numerical tolerance.

### 6.4 Runtime Comparison

| Metric | PyTorch FP32 | ONNX Runtime FP32 |
|---|---:|---:|
| Accuracy | 92.40% | 92.40% |
| Model Size (MiB) | 3.809224 | 3.807319 |
| Mean Latency (ms) | 0.311083 | 0.292980 |
| Median Latency (ms) | 0.295146 | 0.288896 |
| P95 Latency (ms) | 0.345018 | 0.308130 |
| Speedup | 1.0000x | 1.0216x |

![ONNX Latency Comparison](results/task4_latency_comparison.png)

### 6.5 Analysis

The ONNX export preserved the original classification accuracy and predicted class labels for every test image.

Minor floating-point differences were observed, but all differences remained within the required tolerance.

ONNX Runtime achieved a small measured latency improvement compared with PyTorch.

Because the measured speedup is approximately 1.02x, the performance difference is modest and may be affected by normal benchmark variability.

The primary benefit demonstrated by ONNX export is model portability and compatibility with alternative inference runtimes.

---

## 7. Task 5 – Combined Model Optimization

### 7.1 Objective

The objective is to combine the compression techniques investigated in Lab 7 with the numerical precision optimization methods investigated in Lab 8.

### 7.2 Model Variants

Seven model variants were evaluated:

1. Original FP32 teacher model.
2. Structured-pruned FP32 model.
3. Distilled FP32 student model.
4. Dynamically quantized teacher model.
5. Statically quantized teacher model.
6. Structured-pruned model with static INT8 quantization.
7. Distilled student model with static INT8 quantization.

The same calibration subset was used for the static quantization variants.

Every model was evaluated using the complete Fashion-MNIST test dataset.

All seven saved checkpoints passed reload validation.

### 7.3 Final Experimental Comparison

| Model | Parameters | Accuracy | Size (MiB) | Latency (ms) | Compression | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 997434 | 92.40% | 3.809194 | 0.290083 | 1.0000x | 1.0000x |
| Pruned | 476474 | 92.11% | 1.821858 | 0.164459 | 2.0908x | 1.7639x |
| Distilled | 99550 | 90.17% | 0.383420 | 0.121646 | 9.9348x | 2.3846x |
| Dynamic Quant | 997434 | 92.40% | 1.222512 | 0.413125 | 3.1159x | 0.7022x |
| Static Quant | 997434 | 92.31% | 0.960164 | 0.440791 | 3.9672x | 0.6581x |
| Pruned + Quant | 476474 | 92.10% | 0.463033 | 0.237625 | 8.2266x | 1.2208x |
| Distilled + Quant | 99550 | 90.29% | 0.102048 | 0.134105 | 37.3275x | 2.1631x |

Parameter counts refer to the corresponding model architecture before numerical precision conversion.

![Accuracy Comparison](results/task5_accuracy_comparison.png)

![Size Comparison](results/task5_size_comparison.png)

![Latency Comparison](results/task5_latency_comparison.png)

![Accuracy vs Latency](results/task5_accuracy_vs_latency.png)

![Accuracy vs Size](results/task5_accuracy_vs_size.png)

### 7.4 Accuracy Analysis

The original FP32 baseline and dynamic quantization variants achieved the highest observed classification accuracy of 92.40%.

The structured-pruned model retained 92.11% accuracy.

Combining structured pruning with static quantization resulted in 92.10% accuracy, corresponding to only a 0.30 percentage-point decrease relative to the original teacher.

The distilled and quantized model achieved 90.29% accuracy.

Its accuracy was slightly higher than the original distilled model, which achieved 90.17%. This small difference is an observed experimental result and should not be interpreted as proof that quantization generally improves accuracy.

### 7.5 Model Size Analysis

The distilled and quantized model achieved the smallest serialized checkpoint size of approximately 0.1020 MiB.

Its compression ratio was 37.33x relative to the original teacher model.

This demonstrates that architectural compression and reduced numerical precision can provide complementary storage benefits.

The pruned and quantized model also achieved substantial compression while preserving classification accuracy above 92%.

### 7.6 Latency Analysis

The fastest measured model was the FP32 distilled student, with a median latency of 0.121646 ms.

It achieved a 2.38x speedup relative to the original teacher model.

The distilled and quantized variant achieved a 2.16x speedup while providing substantially lower storage requirements.

However, adding quantization to the distilled model slightly increased its latency compared with the FP32 distilled model.

The dynamic and static quantized teacher models were both slower than the original FP32 teacher on the tested QNNPACK backend.

These observations emphasize that model compression and inference acceleration are related but distinct optimization objectives.

---

## 8. Deployment-Oriented Optimization

### 8.1 Cloud Deployment

Recommended model: Original FP32 Teacher.

The original teacher preserves the highest observed accuracy. Cloud environments generally provide greater memory and computational resources than embedded platforms.

The exported ONNX representation provides an additional deployment option when runtime interoperability is important.

### 8.2 Edge Deployment

Recommended model: Structured-pruned FP32 CNN.

The pruned model retains 92.11% accuracy and achieves a 1.76x measured speedup.

It provides a practical compromise between accuracy, computation, and model size.

### 8.3 Mobile Deployment

Recommended model: Pruned + Static INT8.

This model retains 92.10% classification accuracy while reducing checkpoint size to approximately 0.4630 MiB.

It achieves an 8.23x compression ratio and a 1.22x measured speedup relative to the original teacher.

Actual mobile deployment would require validation using a supported mobile inference runtime.

### 8.4 TinyML Deployment

Recommended candidate: Distilled + Static INT8.

The distilled and quantized model provides the smallest checkpoint size and a substantial measured CPU speedup.

However, a serialized checkpoint size of approximately 104.5 KiB does not establish microcontroller compatibility.

Actual TinyML deployment requires validation of:

- Flash memory requirements.
- Peak activation and tensor arena memory.
- Runtime overhead.
- Supported quantized operators.
- Microcontroller-specific inference latency.
- Energy consumption.

### 8.5 Deployment Summary

| Platform | Selected Model | Accuracy | Size (MiB) | Local CPU Latency (ms) |
|---|---|---:|---:|---:|
| Cloud | Baseline FP32 | 92.40% | 3.8092 | 0.2901 |
| Edge | Pruned FP32 | 92.11% | 1.8219 | 0.1645 |
| Mobile | Pruned + Quant | 92.10% | 0.4630 | 0.2376 |
| TinyML | Distilled + Quant candidate | 90.29% | 0.1020 | 0.1341 |

The deployment recommendations are based on local experimental results and qualitative platform constraints, not direct measurements on the target platforms.

---

## 9. Task 6 – Individual Project Milestone

### 9.1 Project Title

AI-Based Traditional Turkish Food Recognition

**Application Name:** Anatolia AI

### 9.2 Problem and Motivation

The objective of this individual project is to
develop an AI application capable of recognizing
traditional Turkish dishes from images.

The project aims to introduce Turkish cuisine
and cultural heritage through machine learning.

The planned application will allow users to
upload food photographs and receive predictions,
ingredients, recipes and cultural information.

This individual project is separate from the
Fashion-MNIST experiments performed in Tasks 1–5.

### 9.3 Dataset

The project uses the TurkishFoods-25 dataset
available through Hugging Face.

Dataset source:

https://huggingface.co/datasets/yunusserhat/TurkishFoods-25

The original dataset contains 11,461 labeled
images belonging to 25 traditional Turkish
food categories.

Examples include baklava, kebap, manti,
lahmacun, simit, borek and Izmir kofte.

The dataset provides predefined training,
validation and test splits.

### 9.4 Data Validation

Before training, the dataset was examined for
invalid images, incorrect labels, duplicate
images and class distribution.

| Validation Metric | Result |
|---|---:|
| Original images | 11,461 |
| Valid images | 11,461 |
| Invalid images | 0 |
| Unique images | 11,370 |
| Exact duplicate groups | 90 |
| Cross-split duplicate groups | 23 |
| Conflicting label groups | 5 |
| Number of classes | 25 |

Exact image duplicates were identified using
SHA-256 hashes of decoded RGB image content
and image dimensions.

![Class Distribution](individual_project/results/class_distribution.png)

### 9.5 Data Leakage Prevention

Cross-split duplicate images may introduce
data leakage and artificially increase
evaluation performance.

A deterministic cleaning strategy was applied.

The cleaning policy prioritized existing
test images over validation images and
validation images over training images.

Only one copy of each consistently labeled
duplicate image was retained.

All copies belonging to duplicate groups
with conflicting class labels were removed.

A total of 96 images were removed.

The original dataset was preserved, and a
separate cleaned dataset was created.

The exact duplicate retention check passed.

This approach does not guarantee the removal
of visually similar or modified duplicate images.

### 9.6 Dataset Splitting

| Split | Original | Removed | Cleaned |
|---|---:|---:|---:|
| Training | 9,168 | 90 | 9,078 |
| Validation | 1,146 | 3 | 1,143 |
| Test | 1,147 | 3 | 1,144 |
| Total | 11,461 | 96 | 11,365 |

All 25 food categories were preserved in
each dataset split.

The training split was used for optimization
of model parameters.

The validation split was used for checkpoint
selection.

The test split was reserved for baseline
performance evaluation after training.

### 9.7 Image Preprocessing

All images were converted to RGB format.

The input image dimensions were 224 × 224 pixels.

Training transformations included:

- Random resized cropping
- Random horizontal flipping
- Random rotation
- Color jitter
- Tensor conversion
- ImageNet normalization

Validation and test transformations included:

- Resize to 256 pixels
- Center crop to 224 × 224 pixels
- Tensor conversion
- ImageNet normalization

Random data augmentation was applied only
to the training split.

ImageNet normalization parameters:

| Channel | Mean | Standard Deviation |
|---|---:|---:|
| Red | 0.485 | 0.229 |
| Green | 0.456 | 0.224 |
| Blue | 0.406 | 0.225 |

The preprocessing pipeline successfully
produced batches with dimensions:

32 × 3 × 224 × 224

### 9.8 Baseline Model Architecture

The baseline uses MobileNetV3-Small, a
lightweight convolutional neural network.

Transfer learning was implemented using
pretrained ImageNet weights.

The final classification layer was replaced
with a new linear layer containing 25 outputs.

All model parameters were trainable.

| Architecture Property | Value |
|---|---:|
| Input channels | 3 |
| Input height | 224 |
| Input width | 224 |
| Output classes | 25 |
| Total parameters | 1,543,481 |
| Trainable parameters | 1,543,481 |
| Estimated FP32 parameter size | 6.1739 MB |

The model architecture was successfully
validated using Apple MPS acceleration.

### 9.9 Training Configuration

| Configuration | Value |
|---|---|
| Framework | PyTorch |
| Architecture | MobileNetV3-Small |
| Pretrained weights | IMAGENET1K_V1 |
| Optimizer | Adam |
| Loss function | Cross-Entropy |
| Epochs | 10 |
| Batch size | 32 |
| Backbone learning rate | 0.0001 |
| Classifier learning rate | 0.001 |
| Training device | Apple MPS |
| DataLoader workers | 0 |
| Random seed | 42 |
| Precision | FP32 |

Separate learning rates were used for the
feature extraction layers and classifier.

The lower backbone learning rate was selected
to preserve useful pretrained image features.

The model checkpoint with the highest
validation accuracy was saved.

### 9.10 Training Results

| Epoch | Train Loss | Train Accuracy | Validation Loss | Validation Accuracy | Validation Macro F1 |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.2623 | 63.09% | 0.7396 | 78.22% | 0.7816 |
| 2 | 0.6508 | 80.17% | 0.6333 | 81.01% | 0.8070 |
| 3 | 0.5103 | 84.30% | 0.5730 | 83.90% | 0.8369 |
| 4 | 0.3940 | 87.94% | 0.5443 | 84.16% | 0.8342 |
| 5 | 0.3114 | 90.00% | 0.5667 | 83.03% | 0.8282 |
| 6 | 0.2866 | 90.61% | 0.5817 | 83.81% | 0.8347 |
| 7 | 0.2350 | 92.37% | 0.6488 | 83.11% | 0.8260 |
| 8 | 0.1999 | 93.46% | 0.6645 | 82.76% | 0.8256 |
| 9 | 0.1812 | 93.74% | 0.5868 | 83.99% | 0.8384 |
| 10 | 0.1480 | 95.32% | 0.5883 | 85.83% | 0.8568 |

The highest validation accuracy was achieved
at epoch 10.

The total training duration was approximately
606.34 seconds.

![Training Accuracy](individual_project/results/training_accuracy.png)

![Training Loss](individual_project/results/training_loss.png)

Training accuracy increased consistently
throughout the experiment.

However, validation performance fluctuated
after the initial epochs.

The difference between final training and
validation accuracy suggests some overfitting.

Further regularization and learning rate
scheduling may improve generalization.

### 9.11 Classification Evaluation

The selected baseline checkpoint was evaluated
on 1,144 held-out test images using the CPU.

| Evaluation Metric | Result |
|---|---:|
| Test loss | 0.691296 |
| Test accuracy | 84.2657% |
| Top-3 accuracy | 95.2797% |
| Macro F1-score | 0.840111 |
| Macro precision | 0.853461 |
| Macro recall | 0.833613 |
| Correct predictions | 964 |
| Incorrect predictions | 180 |

The model correctly classified 964 out of
1,144 test images.

The correct food category appeared among
the three highest-scoring predictions for
approximately 95.28% of the test images.

Macro-averaged metrics were included because
the dataset contains unequal class frequencies.

![Confusion Matrix](individual_project/results/confusion_matrix.png)

Detailed class-level performance is available
in the classification report and confusion
matrix CSV files.

### 9.12 Model Efficiency

The trained FP32 model checkpoint has a
file size of approximately 6.2973 MB.

CPU inference performance was measured using
a preprocessed image with batch size 1.

Benchmark configuration:

| Configuration | Value |
|---|---|
| Device | Apple Silicon CPU |
| Operating system | macOS 26.6.2 |
| CPU threads | 4 |
| Batch size | 1 |
| Warmup runs | 30 |
| Timed runs | 200 |
| Precision | FP32 |

| Performance Metric | Result |
|---|---:|
| Model file size | 6.2973 MB |
| Mean latency | 43.3891 ms |
| Median latency | 40.8346 ms |
| P95 latency | 53.4221 ms |
| P99 latency | 84.2363 ms |
| Standard deviation | 7.5515 ms |
| Minimum latency | 28.8685 ms |
| Maximum latency | 93.0113 ms |

![Inference Latency](individual_project/results/inference_latency.png)

The benchmark measures model inference only.

Image decoding, preprocessing, file upload
and application interface overhead are
excluded from the measurements.

The results establish an initial performance
reference for future model optimization.

### 9.13 Success Criteria

| Metric | Proposed Target | Measured Result | Status |
|---|---|---|---|
| Test accuracy | >= 85% | 84.27% | Not met |
| Baseline model size | <= 10 MB | 6.30 MB | Met |
| CPU mean inference latency | <= 100 ms | 43.39 ms | Met |
| Optimized model size | <= 5 MB | Not measured | Pending |
| Macro F1-score | Reported | 0.8401 | Met |

The baseline successfully achieved the
model size and CPU latency requirements.

Test accuracy was approximately 0.73
percentage points below the proposed target.

The baseline milestone provides a measurable
reference for further development.

The results are reported without modification
to reflect the actual experimental outcome.

### 9.14 Milestone Deliverables

The individual project contains the following
implementation files:

- `individual_project/download_dataset.py`
- `individual_project/validate_dataset.py`
- `individual_project/clean_dataset.py`
- `individual_project/data_pipeline.py`
- `individual_project/model.py`
- `individual_project/train_baseline.py`
- `individual_project/evaluate_baseline.py`
- `individual_project/requirements.txt`

The trained model and experimental evidence:

- [Baseline model](individual_project/checkpoints/food_baseline.pt)
- [Evaluation metrics](individual_project/metrics.json)
- [Dataset information](individual_project/results/dataset_info.json)
- [Data validation](individual_project/results/data_validation.json)
- [Cleaning report](individual_project/results/cleaning_report.json)
- [Duplicate details](individual_project/results/duplicate_details.json)
- [Removed indices](individual_project/results/removed_indices.json)
- [Preprocessing configuration](individual_project/results/preprocessing_config.json)
- [Model information](individual_project/results/model_info.json)
- [Training history](individual_project/results/training_history.csv)
- [Training summary](individual_project/results/training_summary.json)
- [Classification report](individual_project/results/classification_report.csv)
- [Confusion matrix](individual_project/results/confusion_matrix.csv)
- [Test predictions](individual_project/results/test_predictions.csv)
- [CPU benchmark](individual_project/results/baseline_benchmark.csv)

The original and cleaned image datasets
are stored locally and excluded from Git
using the project-specific .gitignore file.

### 9.15 Limitations and Future Work

The baseline was trained using a single
random seed and evaluated on one dataset.

Generalization to independently collected
real-world food photographs has not yet
been established.

The model recognizes only the 25 supported
food categories.

Predicted confidence scores are not guaranteed
to represent calibrated probabilities.

Future work includes:

- Improve model generalization
- Investigate regularization techniques
- Apply INT8 quantization
- Export the model to ONNX
- Validate ONNX numerical consistency
- Compare FP32 and INT8 accuracy
- Compare model size and CPU latency
- Develop the Streamlit web application
- Prepare curated food and cultural information
- Test the application with external photographs

Model optimization and application development
have not yet been completed.

---

## 10. Limitations

The following limitations must be considered when interpreting the experimental results:

1. Manual 4-bit and 2-bit quantization experiments simulate weight reconstruction rather than native low-bit inference.
2. Dynamic quantization affects only linear layers in the evaluated CNN.
3. QNNPACK generated a warning concerning reduce_range behavior.
4. PyTorch quantization APIs and the legacy ONNX exporter generated deprecation warnings.
5. Benchmark results are specific to the tested Apple Silicon CPU, software configuration, and batch size.
6. Small latency differences may be affected by normal system variability.
7. Serialized checkpoint sizes do not represent peak inference memory requirements.
8. Cloud, Edge, Mobile, and TinyML recommendations were not validated on physical target devices.
9. Actual energy consumption was not measured.
10. The individual project uses a random row-based dataset split. Related vehicle models may occur in multiple splits.
11. Generalization to future model years and entirely unseen vehicle models has not been established.
12. Individual project latency excludes preprocessing and application overhead.
13. The individual project recognizes only the 25 supported Turkish food categories. Generalization to independently collected images and unsupported food categories has not yet been established.

## 11. Conclusion

Lab 8 demonstrates the importance of numerical precision optimization and deployment-aware model evaluation.

Manual quantization experiments confirmed that lower numerical precision increases reconstruction error and that per-channel scaling reduces error compared with per-tensor scaling.

Dynamic quantization reduced model storage requirements by 67.91% without reducing classification accuracy.

Static quantization achieved a 74.80% reduction in model size with only a 0.09 percentage-point accuracy decrease.

ONNX export successfully preserved classification predictions, and all 100,000 compared output values remained within the required numerical tolerance.

Combining structured pruning and knowledge distillation with static quantization provided additional compression opportunities. The smallest model achieved a 37.33x compression ratio, while the fastest measured model achieved a 2.38x speedup.

The experiments also demonstrate that quantization does not guarantee lower inference latency. Hardware support, runtime implementation, model architecture, and deployment constraints must be considered together.

The individual project milestone successfully established a reproducible image preprocessing pipeline and a trained MobileNetV3-Small classification baseline. The model achieved a test accuracy of 84.27%, a macro F1-score of 0.8401, a model file size of approximately 6.30 MB, and a model-only mean CPU inference latency of 43.39 ms. The model size and latency targets were achieved, while the proposed 85% test accuracy target was narrowly missed. Further optimization and application development remain planned.

These results provide a reference for subsequent optimization and deployment experiments.

## 12. References

1. Reddi, V. J. Introduction to Machine Learning Systems: Principles and Practices of Engineering Artificially Intelligent Systems. Chapter 10.
2. Vistula University. Machine Learning Laboratory Manual, Lab 8.
3. PyTorch Documentation. https://docs.pytorch.org/
4. ONNX Documentation. https://onnx.ai/
5. ONNX Runtime Documentation. https://onnxruntime.ai/
6. Fashion-MNIST Dataset. https://github.com/zalandoresearch/fashion-mnist
7. TurkishFoods-25 Dataset, Hugging Face.
   https://huggingface.co/datasets/yunusserhat/TurkishFoods-25
8. Scikit-learn Documentation. https://scikit-learn.org/