# Machine Learning – Lab 7
## Model Compression: Pruning and Knowledge Distillation

**Student:** Eyüp Yahya Süzen  
**Student ID:** 73841  
**Course:** Machine Learning [CII5SE039CI]  
**Group:** 01  
**University:** Vistula University

## 1. Overview

This laboratory investigates model compression techniques
using the Fashion-MNIST dataset.

The main objective is to evaluate the trade-offs between
classification accuracy, model size, computational cost,
inference latency, and energy efficiency proxies.

A large Teacher CNN and a compact Student CNN are used
to investigate pruning and knowledge distillation.

## 2. Laboratory Tasks

- Task 1: Oversized baseline CNN training
- Task 2: Global, layer-wise, and structured pruning
- Task 3: Dense and sparse storage analysis
- Task 4: Knowledge distillation
- Task 5: Final efficiency comparison

## 3. Dataset

The Fashion-MNIST dataset contains grayscale clothing images.

- Training samples: 60,000
- Test samples: 10,000
- Image dimensions: 28 x 28
- Number of classes: 10

The dataset is automatically downloaded through torchvision.

## 4. Model Architecture

| Model | Parameters |
|---|---:|
| Teacher CNN | 997,434 |
| Student CNN | 99,550 |

Both models use convolutional layers, ReLU activation,
max pooling, and fully connected classification layers.

## 5. Experimental Configuration

| Setting | Value |
|---|---|
| Device | CPU |
| Random seed | 42 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 128 |
| Baseline epochs | 10 |
| Fine-tuning epochs | 3 |
| Fine-tuning learning rate | 0.0001 |
| Student epochs | 10 |
| Distillation temperature | 4 |
| Distillation alpha | 0.5 |
| Benchmark threads | 1 |
| Benchmark batch size | 1 |
| Warm-up iterations | 50 |
| Measurement iterations | 300 |
| Final benchmark rounds | 3 |

## 6. Project Structure

```text
lab07/
├── config.yaml
├── model.py
├── train.py
├── pruning_study.py
├── structured_pruning.py
├── storage_latency.py
├── distillation_study.py
├── efficiency_comparison.py
├── requirements.txt
├── README.md
├── report.md
├── .gitignore
├── checkpoints/
└── results/
```

The checkpoints and results directories contain
generated experimental outputs.

## 7. Installation

Create a Python virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 8. Running the Experiments

Execute the scripts in the following order:

```bash
python model.py
python -u train.py
python -u pruning_study.py
python -u structured_pruning.py
python -u storage_latency.py
python -u distillation_study.py
python -u efficiency_comparison.py
```

The scripts automatically generate model checkpoints,
CSV result files, and experimental plots.

## 9. Key Results

| Model | Accuracy | Storage (MiB) | Latency (ms) | Speedup |
|---|---:|---:|---:|---:|
| Teacher Baseline | 92.40% | 3.8092 | 0.3009 | 1.00x |
| Global Pruning 50% | 92.84% | 3.8091 | 0.2993 | 1.01x |
| Global Pruning 90% | 92.61% | 1.9124 | 0.3011 | 1.00x |
| Global Pruning 95% | 91.14% | 0.9614 | 0.3018 | 1.00x |
| Structured Pruning 25% | 92.52% | 2.7936 | 0.2290 | 1.31x |
| Structured Pruning 50% | 92.11% | 1.8219 | 0.1674 | 1.80x |
| Plain Student | 91.23% | 0.3834 | 0.1266 | 2.38x |
| Distilled Student | 90.17% | 0.3834 | 0.1231 | 2.44x |

Storage represents the smallest available measured format.
Latency values are obtained from the final common benchmark.

## 10. Experimental Visualizations

### Unstructured Pruning

![Unstructured Pruning](results/task2_unstructured_accuracy.png)

### Structured Pruning

![Structured Pruning](results/task2_structured_accuracy.png)

### Dense vs Sparse Storage

![Storage Comparison](results/task3_storage_comparison.png)

### Knowledge Distillation

![Student Accuracy](results/task4_student_accuracy.png)

### Accuracy vs Latency

![Accuracy vs Latency](results/task5_accuracy_latency.png)

### Compute Efficiency

![Compute Comparison](results/task5_compute_comparison.png)

### Energy Efficiency Proxy

![Energy Proxy](results/task5_energy_proxy.png)

## 11. Main Findings

- Global pruning preserved accuracy better than
  layer-wise pruning at high sparsity levels.
- Unstructured pruning did not provide consistent
  acceleration using dense CPU operations.
- CSR storage reduced file size at 90% and 95% sparsity.
- Structured pruning physically reduced model parameters
  and computational requirements.
- Structured pruning at 50% achieved 92.11% accuracy
  with approximately 1.80x CPU speedup.
- The Student CNN reduced the parameter count by
  approximately 90%.
- Knowledge distillation reduced accuracy by 1.06
  percentage points compared with the plain student
  under the selected experimental configuration.

## 12. Limitations

- Experiments were conducted on a single CPU platform.
- Model training used one random seed.
- The test set was evaluated during training.
- Sparse checkpoints were reconstructed into dense
  tensors for inference.
- MAC calculations include convolutional and linear layers.
- Energy consumption was not directly measured.
- Relative latency was used as an energy proxy under
  an equal-power assumption.

## 13. Conclusion

Model compression requires balancing accuracy, storage,
computational cost, and inference latency.

Global pruning is effective for sparse storage, while
structured pruning offers practical CPU acceleration.

The plain student provides a strong solution for
memory-constrained deployment. Knowledge distillation
did not improve accuracy under the tested configuration.

A complete experimental analysis is available in
[report.md](report.md).

## 14. References

1. Machine Learning Laboratory Manual – Lab 7.
2. Vijay Janapa Reddi, Introduction to Machine Learning
   Systems: Principles and Practices of Engineering
   Artificially Intelligent Systems, Chapter 9.
3. PyTorch Documentation: https://pytorch.org/docs/
4. Fashion-MNIST:
   https://github.com/zalandoresearch/fashion-mnist