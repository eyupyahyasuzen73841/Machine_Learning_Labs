# Lab 7 – Model Compression: Pruning and Knowledge Distillation

**Student Name:** Eyüp Yahya Süzen  
**Student ID:** 73841  
**Course:** Machine Learning [CII5SE039CI]  
**Group:** 01  
**University:** Vistula University  

## 1. Introduction

The objective of this laboratory is to investigate model
compression techniques and their impact on machine
learning system efficiency.

Three pruning approaches and knowledge distillation
were evaluated using the Fashion-MNIST dataset.

The experiments focus on the trade-offs between:

- Classification accuracy
- Model parameters
- Model storage size
- Computational complexity
- CPU inference latency
- Energy efficiency proxies

The final analysis follows the four efficiency pillars:
data, model, compute, and energy efficiency.

## 2. Experimental Setup

### 2.1 Dataset

Fashion-MNIST was used for all experiments.

| Property | Value |
|---|---|
| Training samples | 60,000 |
| Test samples | 10,000 |
| Image dimensions | 28 x 28 |
| Input channels | 1 |
| Number of classes | 10 |
| Normalization mean | 0.5 |
| Normalization standard deviation | 0.5 |

### 2.2 Environment

- Hardware: Apple Silicon MacBook
- Operating system: macOS
- Python: 3.11
- PyTorch: 2.15.0
- Torchvision: 0.29.2
- Training device: CPU
- Random seed: 42

Additional environment information is available in
`results/task5_environment.txt`.

### 2.3 Training Configuration

| Setting | Value |
|---|---|
| Optimizer | Adam |
| Batch size | 128 |
| Learning rate | 0.001 |
| Teacher epochs | 10 |
| Student epochs | 10 |
| Pruning fine-tuning epochs | 3 |
| Fine-tuning learning rate | 0.0001 |
| Distillation temperature | 4 |
| Distillation alpha | 0.5 |

## 3. Task 1 – Oversized Baseline CNN

### 3.1 Architecture

The teacher model was designed with approximately
one million trainable parameters.

| Layer | Configuration |
|---|---|
| Input | 1 x 28 x 28 |
| Convolution 1 | 1 to 32 channels, 3 x 3 |
| Activation | ReLU |
| Pooling | MaxPool 2 x 2 |
| Convolution 2 | 32 to 64 channels, 3 x 3 |
| Activation | ReLU |
| Pooling | MaxPool 2 x 2 |
| Convolution 3 | 64 to 128 channels, 3 x 3 |
| Activation | ReLU |
| Flatten | 6,272 features |
| Fully connected | 6,272 to 144 |
| Activation | ReLU |
| Output | 144 to 10 |

### 3.2 Baseline Results

| Metric | Result |
|---|---:|
| Parameters | 997,434 |
| Training accuracy | 96.91% |
| Test accuracy | 92.40% |
| Test loss | 0.258653 |
| Model size | 3.809224 MiB |
| Training time | 285.45 seconds |
| Initial mean latency | 0.428534 ms |
| Initial median latency | 0.367021 ms |
| Initial P95 latency | 0.684542 ms |
| Final benchmark median latency | 0.300855 ms |

The teacher achieved 92.40% test accuracy after
10 training epochs.

The difference between training and test accuracy,
together with increasing test loss during later epochs,
suggests some overfitting.

![Teacher Accuracy](results/task1_teacher_accuracy.png)

![Teacher Loss](results/task1_teacher_loss.png)

## 4. Task 2 – Magnitude-Based Pruning

Magnitude pruning removes less important weights
according to their absolute values.

All pruning experiments started from the same
pretrained teacher checkpoint.

For unstructured pruning, masks were maintained
during three fine-tuning epochs to prevent removed
weights from becoming nonzero again.

### 4.1 Global Unstructured Pruning

Global pruning ranks weights across all selected
convolutional and linear layers.

The weights with the smallest absolute magnitudes
are removed until the target sparsity is reached.

| Sparsity | Before Fine-Tuning | After Fine-Tuning |
|---:|---:|---:|
| 0% | 92.40% | 92.75% |
| 25% | 92.43% | 92.74% |
| 50% | 92.38% | 92.84% |
| 75% | 92.18% | 92.78% |
| 90% | 84.32% | 92.61% |
| 95% | 57.63% | 91.14% |

Global pruning preserved classification accuracy
even at high sparsity levels after fine-tuning.

At 90% sparsity, accuracy recovered from 84.32%
to 92.61%.

The highest observed test accuracy was 92.84%
at 50% global sparsity.

The 0% sparsity control also received three additional
training epochs. Therefore, improvements over the
original baseline cannot be attributed entirely
to pruning.

### 4.2 Layer-wise Unstructured Pruning

Layer-wise pruning applies the target sparsity
independently to each selected layer.

| Sparsity | Before Fine-Tuning | After Fine-Tuning |
|---:|---:|---:|
| 0% | 92.40% | 92.75% |
| 25% | 91.92% | 92.80% |
| 50% | 79.08% | 92.43% |
| 75% | 33.88% | 90.95% |
| 90% | 20.21% | 85.75% |
| 95% | 9.37% | 75.92% |

Layer-wise pruning produced a larger accuracy
reduction at high sparsity levels.

Applying the same sparsity to every layer can
remove important weights from sensitive layers.

Global pruning performed better at 50%, 75%,
90%, and 95% sparsity in the final results.

![Unstructured Pruning](results/task2_unstructured_accuracy.png)

![Accuracy Recovery](results/task2_accuracy_recovery.png)

### 4.3 Structured Pruning

Structured pruning removes entire convolutional
filters rather than individual weights.

Filters were ranked using their L2 norms.

The filters with the smallest L2 norms were
physically removed. Corresponding input channels
and classifier connections were also removed.

Filter rankings were calculated from the original
teacher layers.

The reduced architectures were fine-tuned for
three epochs.

| Target | Actual Filter Reduction | Remaining Channels |
|---:|---:|---|
| 10% | 9.82% | 29, 58, 115 |
| 25% | 25.00% | 24, 48, 96 |
| 50% | 50.00% | 16, 32, 64 |

The 10% target resulted in 9.82% actual filter
reduction because channel counts must be integers.

| Model | Parameters | Parameter Reduction |
|---|---:|---:|
| Teacher | 997,434 | 0.00% |
| Structured 10% | 888,665 | 10.90% |
| Structured 25% | 731,194 | 26.69% |
| Structured 50% | 476,474 | 52.23% |

| Target | Before Fine-Tuning | After Fine-Tuning |
|---:|---:|---:|
| 10% | 92.02% | 92.73% |
| 25% | 90.87% | 92.52% |
| 50% | 83.09% | 92.11% |

Structured pruning at 50% reduced the parameter
count by 52.23% while maintaining 92.11%
classification accuracy.

The accuracy loss relative to the original
teacher was only 0.29 percentage points.

![Structured Accuracy](results/task2_structured_accuracy.png)

![Parameter Reduction](results/task2_structured_parameters.png)

### 4.4 Pruning Comparison

Global pruning is more suitable for preserving
accuracy at high unstructured sparsity levels.

Structured pruning provides a practical advantage
because it changes the actual model dimensions.

Weight sparsity and filter reduction are different
metrics and should not be interpreted as identical.

## 5. Task 3 – Storage and Hardware Latency

### 5.1 Dense and Sparse Storage

Unstructured pruning introduces zero-valued weights
without changing the original tensor dimensions.

Dense serialization continues to store these
zero-valued entries.

Compressed Sparse Row (CSR) representation was
used to investigate sparse storage efficiency.

Convolutional weight tensors were flattened into
matrices before CSR conversion.

Bias tensors were retained in dense format.

All sparse checkpoints were reconstructed and
verified against the original dense weights.

### 5.2 Storage Results

| Sparsity | Dense (MiB) | Global CSR (MiB) | Layer-wise CSR (MiB) |
|---:|---:|---:|---:|
| 0% | 3.8091 | 19.0281 | 19.0282 |
| 25% | 3.8091 | 14.2735 | 14.2738 |
| 50% | 3.8091 | 9.5192 | 9.5195 |
| 75% | 3.8091 | 4.7648 | 4.7652 |
| 90% | 3.8091 | 1.9124 | 1.9124 |
| 95% | 3.8091 | 0.9614 | 0.9615 |

Sparse storage introduced additional index
and serialization overhead.

Among the evaluated sparsity levels, CSR became
smaller than dense storage at 90% and 95%.

At 95% global sparsity, the serialized CSR
checkpoint was approximately 74.76% smaller
than its dense representation.

These results are specific to the implemented
CSR serialization format.

![Storage Comparison](results/task3_storage_comparison.png)

### 5.3 Latency Measurement Methodology

CPU inference latency was measured using:

- Batch size: 1
- CPU threads: 1
- Warm-up iterations: 50 per round
- Measurement iterations: 300 per round
- Benchmark rounds: 3
- Randomized model evaluation order
- Inference mode without gradient computation

Each model received 900 timed inference measurements
across three rounds.

The reported median latency is the median of
the three round-level medians.

### 5.4 Unstructured Pruning Latency

Unstructured pruning did not produce consistent
CPU acceleration.

Dense convolutional and linear operations still
process tensors with their original dimensions,
including zero-valued weights.

A sparse-aware kernel or compatible hardware
would be required to exploit unstructured sparsity
for computational acceleration.

The CSR checkpoints were used for storage analysis,
not direct sparse inference.

![Unstructured Latency](results/task3_unstructured_latency.png)

### 5.5 Structured Pruning Latency

The Task 3 benchmark produced the following results:

| Model | Median Latency | Speedup |
|---|---:|---:|
| Teacher | 0.294667 ms | 1.00x |
| Structured 10% | 0.296063 ms | 1.00x |
| Structured 25% | 0.237042 ms | 1.24x |
| Structured 50% | 0.168916 ms | 1.74x |

Structured pruning reduced the actual number of
operations by decreasing channel dimensions.

The 50% structured model demonstrated practical
CPU acceleration.

![Structured Latency](results/task3_structured_latency.png)

## 6. Task 4 – Knowledge Distillation

### 6.1 Student Architecture

A compact Student CNN was designed with
99,550 trainable parameters.

| Layer | Configuration |
|---|---|
| Input | 1 x 28 x 28 |
| Convolution 1 | 1 to 16 channels, 3 x 3 |
| Activation | ReLU |
| Pooling | MaxPool 2 x 2 |
| Convolution 2 | 16 to 32 channels, 3 x 3 |
| Activation | ReLU |
| Pooling | MaxPool 2 x 2 |
| Flatten | 1,568 features |
| Fully connected | 1,568 to 60 |
| Activation | ReLU |
| Output | 60 to 10 |

The student contains approximately 90.02% fewer
parameters than the teacher.

### 6.2 Plain Student

The plain student was trained using the original
class labels and cross-entropy loss.

### 6.3 Distilled Student

The distilled student was trained using both
ground-truth labels and teacher predictions.

The teacher parameters remained frozen.

Following the laboratory manual, the loss
function was implemented as:

L = alpha * CE(y, student_logits)
    + (1 - alpha) * T^2 * KL(P_student || P_teacher)

where:

- CE is cross-entropy loss.
- KL is Kullback-Leibler divergence.
- T is the distillation temperature.
- P_student is softmax(student_logits / T).
- P_teacher is softmax(teacher_logits / T).
- T = 4.
- alpha = 0.5.

The KL direction follows the laboratory manual.
Other distillation implementations may use the
opposite KL direction.

Both student experiments used the same architecture,
initialization seed, optimizer, training dataset,
batch size, and number of epochs.

### 6.4 Distillation Results

| Metric | Teacher | Plain Student | Distilled Student |
|---|---:|---:|---:|
| Parameters | 997,434 | 99,550 | 99,550 |
| Test accuracy | 92.40% | 91.23% | 90.17% |
| Test loss | 0.2587 | 0.2491 | 0.3372 |
| Model size (MiB) | 3.8092 | 0.3834 | 0.3834 |
| Training time (s) | 285.45 | 115.78 | 188.27 |
| Task 4 latency (ms) | 0.323417 | 0.127855 | 0.127833 |
| Task 4 speedup | 1.00x | 2.53x | 2.53x |

Knowledge distillation did not improve the student
accuracy under the selected experimental settings.

The distilled student achieved 90.17% accuracy,
compared with 91.23% for the plain student.

The difference was -1.06 percentage points.

The distilled student also required more training
time because teacher predictions were generated
during training.

Possible explanations include the temperature,
loss weighting, KL direction, teacher generalization,
student capacity, and limited training budget.

These explanations remain hypotheses because
additional ablation experiments were not conducted.

![Student Accuracy](results/task4_student_accuracy.png)

![Student Loss](results/task4_student_loss.png)

![Student Size](results/task4_size_comparison.png)

## 7. Task 5 – Final Efficiency Comparison

All 18 model variants were evaluated in a final
common benchmarking session.

The following table summarizes the four
efficiency pillars.

- Data: test accuracy and stage training epochs.
- Model: parameter count and available storage size.
- Compute: dense MACs, latency, and speedup.
- Energy: normalized latency-based energy proxy.

### 7.1 Final Comparison Table

| Model | Epochs | Accuracy (%) | Parameters | Storage (MiB) | MACs (M) | Latency (ms) | Speedup | Energy Proxy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Teacher | 10 | 92.40 | 997434 | 3.8092 | 8.356 | 0.300855 | 1.000 | 1.0000 |
| Global 0% | 3 | 92.75 | 997434 | 3.8091 | 8.356 | 0.312834 | 0.962 | 1.0398 |
| Global 25% | 3 | 92.74 | 997434 | 3.8091 | 8.356 | 0.305604 | 0.984 | 1.0158 |
| Global 50% | 3 | 92.84 | 997434 | 3.8091 | 8.356 | 0.299270 | 1.005 | 0.9947 |
| Global 75% | 3 | 92.78 | 997434 | 3.8091 | 8.356 | 0.290604 | 1.035 | 0.9659 |
| Global 90% | 3 | 92.61 | 997434 | 1.9124 | 8.356 | 0.301062 | 0.999 | 1.0007 |
| Global 95% | 3 | 91.14 | 997434 | 0.9614 | 8.356 | 0.301813 | 0.997 | 1.0032 |
| Layer-wise 0% | 3 | 92.75 | 997434 | 3.8091 | 8.356 | 0.318375 | 0.945 | 1.0582 |
| Layer-wise 25% | 3 | 92.80 | 997434 | 3.8092 | 8.356 | 0.299542 | 1.004 | 0.9956 |
| Layer-wise 50% | 3 | 92.43 | 997434 | 3.8092 | 8.356 | 0.300063 | 1.003 | 0.9974 |
| Layer-wise 75% | 3 | 90.95 | 997434 | 3.8092 | 8.356 | 0.313062 | 0.961 | 1.0406 |
| Layer-wise 90% | 3 | 85.75 | 997434 | 1.9124 | 8.356 | 0.313063 | 0.961 | 1.0406 |
| Layer-wise 95% | 3 | 75.92 | 997434 | 0.9615 | 8.356 | 0.317479 | 0.948 | 1.0553 |
| Structured 10% | 3 | 92.73 | 888665 | 3.3941 | 6.926 | 0.297313 | 1.012 | 0.9882 |
| Structured 25% | 3 | 92.52 | 731194 | 2.7936 | 4.912 | 0.228979 | 1.314 | 0.7611 |
| Structured 50% | 3 | 92.11 | 476474 | 1.8219 | 2.372 | 0.167416 | 1.797 | 0.5565 |
| Plain Student | 10 | 91.23 | 99550 | 0.3834 | 1.111 | 0.126625 | 2.376 | 0.4209 |
| Distilled Student | 10 | 90.17 | 99550 | 0.3834 | 1.111 | 0.123084 | 2.444 | 0.4091 |

Storage represents the smallest available measured
serialization format for each model.

The pruning epoch counts represent additional
fine-tuning epochs after teacher training.

All models used the same 60,000 training samples
and 10,000 test samples.

The full comparison, including nonzero parameters,
weight sparsity, dense and sparse storage sizes,
FLOPs, and detailed latency metrics, is available
in the following files:

- `results/task5_efficiency_comparison.csv`
- `results/task5_final_comparison.csv`

### 7.2 Data Efficiency

No additional training images were introduced
during model compression.

Pruning reused the pretrained teacher and required
three additional fine-tuning epochs per variant.

Knowledge distillation reused the same dataset
but introduced additional supervisory information
through teacher predictions.

The plain student achieved higher accuracy than
the distilled student under an equal student
training epoch budget.

This experiment does not establish that any
method requires fewer unique training samples.

### 7.3 Model Efficiency

Unstructured pruning reduced the number of nonzero
weights without changing the original tensor
dimensions or total parameter count.

Structured pruning physically reduced the model
parameter count.

The 50% structured model retained 476,474 parameters,
representing a 52.23% parameter reduction.

Both student models contained 99,550 parameters
and required approximately 0.3834 MiB of storage.

The plain student was the smallest observed
serialized model.

![Accuracy vs Size](results/task5_accuracy_size.png)

### 7.4 Compute Efficiency

Multiply-accumulate operations were calculated
for convolutional and linear layers.

Approximate FLOPs were calculated as:

FLOPs = 2 * MACs

| Model | Dense MACs | Approximate FLOPs |
|---|---:|---:|
| Teacher | 8,355,744 | 16,711,488 |
| Global Pruning | 8,355,744 | 16,711,488 |
| Layer-wise Pruning | 8,355,744 | 16,711,488 |
| Structured 10% | 6,926,022 | 13,852,044 |
| Structured 25% | 4,912,416 | 9,824,832 |
| Structured 50% | 2,372,256 | 4,744,512 |
| Student CNN | 1,110,744 | 2,221,488 |

Unstructured pruning did not reduce dense
operation counts.

Nonzero MAC counts were also calculated to
represent theoretical sparse computation.

These counts do not represent measured sparse
hardware execution.

Structured pruning at 50% reduced dense MACs
by approximately 71.61%.

The student architecture reduced dense MACs
by approximately 86.71%.

![Compute Comparison](results/task5_compute_comparison.png)

![Accuracy vs Latency](results/task5_accuracy_latency.png)

![Speedup Comparison](results/task5_speedup.png)

### 7.5 Energy Efficiency

Physical energy consumption was not directly
measured in this laboratory.

A normalized latency-based energy proxy was
used under an equal-average-power assumption:

Relative energy proxy =
    Model median latency / Teacher median latency

| Model | Relative Energy Proxy | Proxy Reduction |
|---|---:|---:|
| Teacher | 1.0000 | 0.00% |
| Global 90% | 1.0007 | -0.07% |
| Structured 25% | 0.7611 | 23.89% |
| Structured 50% | 0.5565 | 44.35% |
| Plain Student | 0.4209 | 57.91% |
| Distilled Student | 0.4091 | 59.09% |

Lower computational requirements and shorter
execution times may reduce energy consumption.

However, actual energy depends on power usage,
hardware architecture, memory access, and
runtime behavior.

These proxy values must not be interpreted as
measured energy savings in joules or watt-hours.

![Energy Proxy](results/task5_energy_proxy.png)

## 8. Discussion

### 8.1 Accuracy-Oriented Deployment

Global pruning at 50% achieved the highest observed
test accuracy of 92.84%.

However, its dense architecture did not provide
a substantial inference speedup.

### 8.2 Storage-Constrained Deployment

Global pruning at 90% preserved 92.61% accuracy
while reducing the available CSR storage size
to approximately 1.9124 MiB.

At 95% sparsity, CSR storage decreased further
to 0.9614 MiB, with an accuracy of 91.14%.

Sparse storage is particularly useful when
checkpoint size is a primary constraint.

### 8.3 Latency-Oriented Deployment

Structured pruning at 50% achieved:

- Test accuracy: 92.11%
- Parameter reduction: 52.23%
- Dense MAC reduction: approximately 71.61%
- Median latency: 0.167416 ms
- Speedup: approximately 1.80x

This model provides a favorable balance between
accuracy and CPU inference efficiency.

### 8.4 Resource-Constrained Deployment

The plain student achieved 91.23% accuracy with
only 99,550 parameters and approximately 0.3834 MiB
of serialized model storage.

Its final measured speedup was approximately 2.38x.

Although the distilled student recorded slightly
lower latency, both students have the same
architecture and computational complexity.

The small latency difference should not be
interpreted as a reliable architectural advantage.

The plain student is preferable under the tested
conditions because it achieved higher accuracy
with similar deployment costs.

## 9. Limitations

1. All experiments were conducted on one CPU platform.
2. Model training used a single random seed.
3. The test set was evaluated after each training epoch.
4. No independent validation set was used.
5. Dense CPU kernels were used for latency measurements.
6. Sparse storage was not evaluated using sparse inference.
7. MAC and FLOP estimates exclude activation, pooling,
   and other supporting operations.
8. Physical energy consumption was not measured.
9. Pruning training times exclude the original
   teacher training cost.
10. Distillation hyperparameters were not independently
    optimized.
11. Small latency differences may reflect normal
    runtime variability.

## 10. Conclusion

This laboratory investigated the effectiveness of
pruning and knowledge distillation for model compression.

Global unstructured pruning preserved accuracy
better than layer-wise pruning at high sparsity levels.

Sparse CSR storage reduced checkpoint size at
sufficiently high sparsity, but unstructured pruning
did not provide consistent dense CPU acceleration.

Structured pruning reduced actual model dimensions,
parameter counts, computational requirements,
and inference latency.

The 50% structured pruning configuration achieved
92.11% accuracy and approximately 1.80x CPU speedup,
making it a strong accuracy-latency compromise.

The compact plain student achieved 91.23% accuracy
with approximately 90% fewer parameters than
the original teacher.

Knowledge distillation did not improve accuracy
under the selected configuration. The distilled
student achieved 1.06 percentage points lower
accuracy than the plain student.

The results demonstrate that model compression
methods must be selected according to deployment
constraints rather than parameter sparsity alone.

Accuracy, storage, computational cost, and actual
hardware latency should be evaluated together.

## 11. References

1. Machine Learning Laboratory Manual – Lab 7:
   Model Compression and Knowledge Distillation.
2. Vijay Janapa Reddi, Introduction to Machine Learning
   Systems: Principles and Practices of Engineering
   Artificially Intelligent Systems, Chapter 9.
3. PyTorch Documentation:
   https://pytorch.org/docs/
4. Fashion-MNIST Dataset:
   https://github.com/zalandoresearch/fashion-mnist