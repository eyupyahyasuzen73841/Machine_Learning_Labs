# Machine Learning Labs

## Student Information

| Information | Details |
|---|---|
| Full Name | Eyüp Yahya Süzen |
| Student ID | 73841 |
| University | Vistula University |
| Specialization | Engineering of Artificial Intelligence |
| Course | Machine Learning |
| Course Code | CII5SE039CI |
| Group | 01 |
| Academic Year | 2026/2027 |

## About This Repository

This repository contains my laboratory assignments,
machine learning experiments, source code, reports,
trained models, and individual project development.

The main purpose is to understand machine learning
systems, model training, optimization, deployment,
and hardware performance.

## Laboratory Assignments

| Lab | Topic | Status |
|---|---|---|
| [Lab 01](lab01/) | Git and GitHub Fundamentals | Completed |
| [Lab 02](lab02/) | Neural Networks from Scratch | Completed |
| [Lab 03](lab03/) | Neural Network Architectures with PyTorch | Completed |
| [Lab 04](lab04/) | Data Processing and Feature Engineering | Completed |
| [Lab 05](lab05/) | Automatic Differentiation | Completed |
| [Lab 06](lab06/) | Training Pipeline and Profiling | Completed |
| [Lab 07](lab07/) | Pruning and Knowledge Distillation | Completed |
| [Lab 08](lab08/) | Quantization and ONNX Export | Completed |
| [Lab 09](lab09/) | Benchmarking and Hardware Performance | Completed |

## Technologies and Tools

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Hugging Face Datasets
- Pillow
- MLflow
- ONNX
- ONNX Runtime
- CodeCarbon
- YAML
- Git and GitHub
- Visual Studio Code
- Jupyter Notebook
- Apple MPS

## Individual Project

### AI-Based Traditional Turkish Food Recognition

**Application Name:** Anatolia AI

**Current Stage:** Baseline Model Completed

The objective of this project is to develop an
AI-based application that recognizes traditional
Turkish dishes from photographs.

The project aims to introduce Turkish cuisine,
traditional recipes and cultural heritage to
people from different countries.

The individual project is separate from the
regular laboratory experiments.

### Dataset

The project uses the TurkishFoods-25 dataset
available through Hugging Face.

The original dataset contains 11,461 images
representing 25 traditional Turkish food categories.

| Dataset Split | Original | Removed | Cleaned |
|---|---:|---:|---:|
| Training | 9,168 | 90 | 9,078 |
| Validation | 1,146 | 3 | 1,143 |
| Test | 1,147 | 3 | 1,144 |
| Total | 11,461 | 96 | 11,365 |

### Dataset Validation

| Validation Metric | Result |
|---|---:|
| Original images | 11,461 |
| Valid images | 11,461 |
| Invalid images | 0 |
| Unique images before cleaning | 11,370 |
| Exact duplicate groups | 90 |
| Cross-split duplicate groups | 23 |
| Conflicting label groups | 5 |
| Removed images | 96 |
| Cleaned dataset size | 11,365 |
| Supported food categories | 25 |

The original dataset is preserved locally.

Duplicate images and conflicting label groups
were removed to reduce data leakage.

All 25 food categories were preserved.

The original and cleaned datasets are excluded
from Git through the project-specific .gitignore file.

[Dataset Source](https://huggingface.co/datasets/yunusserhat/TurkishFoods-25)

[Dataset Documentation](lab08/individual_project/DATA_SOURCE.md)

### Supported Food Categories

| ID | Turkish Food |
|---:|---|
| 0 | Aşure |
| 1 | Baklava |
| 2 | Biber Dolması |
| 3 | Börek |
| 4 | Çiğ Köfte |
| 5 | Enginar |
| 6 | Et Sote |
| 7 | Gözleme |
| 8 | Hamsi |
| 9 | Hünkar Beğendi |
| 10 | İçli Köfte |
| 11 | Ispanak |
| 12 | İzmir Köfte |
| 13 | Karnıyarık |
| 14 | Kebap |
| 15 | Kısır |
| 16 | Kuru Fasulye |
| 17 | Lahmacun |
| 18 | Lokum |
| 19 | Mantı |
| 20 | Mücver |
| 21 | Pirinç Pilavı |
| 22 | Simit |
| 23 | Taze Fasulye |
| 24 | Yaprak Sarma |

### Data Processing Pipeline

The implemented data pipeline includes:

- Dataset downloading
- Image and label validation
- Class distribution analysis
- Exact duplicate detection
- Cross-split duplicate removal
- Conflicting label removal
- RGB image conversion
- Image resizing and cropping
- Tensor conversion
- ImageNet normalization
- Training-only data augmentation
- PyTorch Dataset and DataLoader integration

The final model input size is 3 × 224 × 224.

Random transformations are applied only
to the training dataset.

The validation and test datasets use
deterministic preprocessing transformations.

### Model Architecture

The baseline model uses MobileNetV3-Small,
a lightweight convolutional neural network.

Transfer learning is implemented using
pretrained ImageNet weights.

The original classification layer is replaced
with a new linear layer containing 25 outputs.

All model parameters are trainable.

| Model Property | Value |
|---|---|
| Architecture | MobileNetV3-Small |
| Framework | PyTorch |
| Task | Image Classification |
| Input size | 3 × 224 × 224 |
| Output classes | 25 |
| Total parameters | 1,543,481 |
| Trainable parameters | 1,543,481 |
| Pretrained weights | ImageNet IMAGENET1K_V1 |
| Precision | FP32 |

### Training Configuration

| Configuration | Value |
|---|---|
| Optimizer | Adam |
| Loss function | Cross-Entropy |
| Epochs | 10 |
| Batch size | 32 |
| Backbone learning rate | 0.0001 |
| Classifier learning rate | 0.001 |
| Training device | Apple MPS |
| Evaluation device | CPU |
| DataLoader workers | 0 |
| Random seed | 42 |
| Selected checkpoint | Epoch 10 |

The best model checkpoint was selected using
validation accuracy.

The test dataset was not used for training
or checkpoint selection.

### Baseline Model Results

| Metric | Result |
|---|---:|
| Training accuracy | 95.32% |
| Validation accuracy | 85.83% |
| Validation macro F1-score | 0.8568 |
| Test accuracy | 84.27% |
| Top-3 test accuracy | 95.28% |
| Test macro F1-score | 0.8401 |
| Macro precision | 0.8535 |
| Macro recall | 0.8336 |
| Test loss | 0.6913 |
| Correct predictions | 964 |
| Incorrect predictions | 180 |
| Total test images | 1,144 |
| Model parameters | 1,543,481 |
| Model size | 6.2973 MB |
| Training duration | 606.34 seconds |

### CPU Inference Performance

| Metric | Result |
|---|---:|
| Mean latency | 43.3891 ms |
| Median latency | 40.8346 ms |
| P95 latency | 53.4221 ms |
| P99 latency | 84.2363 ms |
| Minimum latency | 28.8685 ms |
| Maximum latency | 93.0113 ms |
| Standard deviation | 7.5515 ms |

Benchmark configuration:

- Apple Silicon CPU
- Four CPU threads
- FP32 precision
- Batch size 1
- 30 warmup runs
- 200 timed runs

Inference latency measures model execution
only and excludes image preprocessing,
file uploads and application overhead.

### Experimental Evidence

#### Dataset Class Distribution

![Class Distribution](lab08/individual_project/results/class_distribution.png)

#### Training and Validation Accuracy

![Training Accuracy](lab08/individual_project/results/training_accuracy.png)

#### Training and Validation Loss

![Training Loss](lab08/individual_project/results/training_loss.png)

#### Confusion Matrix

![Confusion Matrix](lab08/individual_project/results/confusion_matrix.png)

#### CPU Inference Latency

![Inference Latency](lab08/individual_project/results/inference_latency.png)

### Target Performance

| Metric | Target | Current Result | Status |
|---|---|---|---|
| Test accuracy | >= 85% | 84.27% | Not met |
| Baseline model size | <= 10 MB | 6.30 MB | Met |
| Optimized model size | <= 5 MB | Not measured | Pending |
| CPU mean inference latency | <= 100 ms | 43.39 ms | Met |
| Supported food categories | 25 | 25 | Met |
| Macro F1-score | Reported | 0.8401 | Met |

The baseline model achieved the proposed
model size and CPU inference latency targets.

Test accuracy was approximately 0.73
percentage points below the proposed target.

The baseline provides a measurable reference
for further model improvement and optimization.

### Limitations

- The model recognizes only 25 supported food categories.
- The baseline accuracy target has not yet been achieved.
- Training and validation results suggest some overfitting.
- Exact duplicate removal does not guarantee the removal of near-duplicate images.
- The model was trained using a single random seed.
- External real-world photographs have not yet been evaluated.
- Prediction confidence is not guaranteed to be calibrated.
- INT8 optimization and ONNX export of the individual project model have not yet been completed.
- The web application is not yet implemented.

### Planned Model Optimization

- Improve model generalization
- Investigate regularization techniques
- Investigate learning rate scheduling
- Apply INT8 quantization
- Export the model to ONNX
- Validate ONNX numerical consistency
- Compare FP32 and INT8 accuracy
- Compare model file sizes
- Compare CPU inference performance
- Select an appropriate deployment configuration

### Planned Application Features

- AI-based Turkish food recognition
- Image upload and camera input
- Prediction confidence
- Top three predictions
- Traditional ingredient information
- Recipe information
- Cultural and regional information
- Turkish and English language support
- Model performance visualization
- Interactive Streamlit interface

Food ingredients, recipes and cultural
information will be provided through a
separate curated information source.

### Planned Application Workflow

```text
User uploads a food photograph
              |
              v
Image preprocessing
              |
              v
MobileNetV3-Small model
              |
              v
Food classification
              |
              v
Top three predictions
              |
              v
Food information retrieval
              |
              v
Anatolia AI web interface
```

### Expected Results

A functional AI-based web application that
recognizes 25 traditional Turkish dishes
and introduces Turkish food culture.

The optimized model is expected to provide
a balance between accuracy, model size
and inference speed.

The application is intended for educational
and cultural exploration purposes.

### Project Progress

- [x] New project topic selection
- [x] Updated project proposal preparation
- [x] Dataset selection
- [x] Instructor approval
- [x] Dataset downloading
- [x] Dataset validation
- [x] Duplicate detection
- [x] Dataset cleaning
- [x] Image preprocessing
- [x] CNN model implementation
- [x] Transfer learning implementation
- [x] Baseline model training
- [x] Baseline test evaluation
- [x] CPU inference benchmarking
- [x] Experimental visualization
- [x] Dataset documentation
- [x] Lab 8 milestone documentation
- [ ] Model generalization improvement
- [ ] INT8 quantization
- [ ] ONNX export
- [ ] Optimized model evaluation
- [ ] Food information database
- [ ] Streamlit web application development
- [ ] Application testing
- [ ] Final project evaluation

### Project Files and Documentation

- [Individual Project Proposal (PDF)](Individual_Project_Proposal_73841.pdf)
- [Project Implementation](lab08/individual_project/)
- [Dataset Documentation](lab08/individual_project/DATA_SOURCE.md)
- [Lab 6 README](lab06/README.md)
- [Lab 8 README](lab08/README.md)
- [Lab 8 Laboratory Report](lab08/report.md)
- [Baseline Model](lab08/individual_project/checkpoints/food_baseline.pt)
- [Evaluation Metrics](lab08/individual_project/metrics.json)
- [Dataset Information](lab08/individual_project/results/dataset_info.json)
- [Data Validation](lab08/individual_project/results/data_validation.json)
- [Cleaning Report](lab08/individual_project/results/cleaning_report.json)
- [Preprocessing Configuration](lab08/individual_project/results/preprocessing_config.json)
- [Model Information](lab08/individual_project/results/model_info.json)
- [Training History](lab08/individual_project/results/training_history.csv)
- [Training Summary](lab08/individual_project/results/training_summary.json)
- [Classification Report](lab08/individual_project/results/classification_report.csv)
- [Confusion Matrix Data](lab08/individual_project/results/confusion_matrix.csv)
- [Test Predictions](lab08/individual_project/results/test_predictions.csv)
- [CPU Benchmark](lab08/individual_project/results/baseline_benchmark.csv)

## Laboratory Progress

All nine laboratory assignments have been completed.

The updated individual project baseline milestone
has been completed.

Individual project optimization and application
development remain in progress.

## Repository Structure

```text
Machine_Learning_Labs/
├── lab01/
├── lab02/
├── lab03/
├── lab04/
├── lab05/
├── lab06/
├── lab07/
├── lab08/
│   ├── checkpoints/
│   ├── exports/
│   ├── results/
│   ├── individual_project/
│   │   ├── checkpoints/
│   │   │   └── food_baseline.pt
│   │   ├── data/ (local only)
│   │   ├── results/
│   │   ├── DATA_SOURCE.md
│   │   ├── download_dataset.py
│   │   ├── validate_dataset.py
│   │   ├── clean_dataset.py
│   │   ├── data_pipeline.py
│   │   ├── model.py
│   │   ├── train_baseline.py
│   │   ├── evaluate_baseline.py
│   │   ├── metrics.json
│   │   ├── requirements.txt
│   │   └── .gitignore
│   ├── README.md
│   └── report.md
├── lab09/
├── Individual_Project_Proposal_73841.pdf
├── .gitignore
├── README.md
└── requirements.txt
```

## Installation

Clone the repository:

```bash
git clone https://github.com/eyupyahyasuzen73841/Machine_Learning_Labs.git
cd Machine_Learning_Labs
```

Create a Python virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

For individual laboratory experiments, refer to
the README and requirements files inside each
laboratory directory.

## Individual Project Reproduction

Navigate to the individual project directory:

```bash
cd lab08/individual_project
```

Create a separate Python environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Configure trusted SSL certificates if required:

```bash
export SSL_CERT_FILE="$(python -m certifi)"
```

Download and prepare the dataset:

```bash
python download_dataset.py
python validate_dataset.py
python clean_dataset.py
python data_pipeline.py
```

Validate the model architecture:

```bash
python model.py
```

Train the baseline model:

```bash
python train_baseline.py
```

Evaluate the trained model:

```bash
python evaluate_baseline.py
```

The trained model is saved in the checkpoints
directory.

Experimental metrics, CSV files and visualizations
are saved in the results directory and metrics.json.

Training again may overwrite the existing
baseline checkpoint and experimental results.

The original results should be backed up before
repeating the training experiment.

## Learning Objectives

- Understanding machine learning fundamentals
- Building neural networks
- Preparing and processing datasets
- Implementing transfer learning
- Performing image classification
- Improving training efficiency
- Preventing data leakage
- Evaluating classification performance
- Compressing neural network models
- Applying quantization techniques
- Exporting models for deployment
- Measuring hardware performance
- Evaluating energy efficiency
- Developing practical AI applications

## Author

**Eyüp Yahya Süzen**

Student ID: 73841

Vistula University

Engineering of Artificial Intelligence

## Purpose

This repository is maintained for educational and
academic purposes as part of the Machine Learning course.
---

## Lab 10 – Deployment and MLOps

### Implemented Features

- FastAPI REST API for Fashion-MNIST classification
- FP32 TeacherCNN model deployment
- Input schema and validation
- Automated preprocessing and API tests
- Accuracy regression testing
- Locust concurrent load testing
- GitHub Actions continuous integration
- Request monitoring and JSONL logging
- Kolmogorov-Smirnov drift detection
- Controlled data drift simulation
- Retraining policy
- Hidden technical debt analysis

### Experimental Results

| Metric | Result |
|---|---:|
| Regression accuracy | 92.70% |
| Required accuracy | 90.40% |
| Local automated tests | 16/16 |
| Load-test requests | 31216 |
| Load-test failures | 0 |
| Maximum tested concurrent users | 100 |
| Maximum measured throughput | 654.48 requests/s |
| Normal input accuracy | 93.00% |
| Shifted input accuracy | 64.50% |
| Accuracy degradation | 28.50 percentage points |
| Drift alert | Successfully triggered |

### Continuous Integration

- [Successful CI run](https://github.com/eyupyahyasuzen73841/Machine_Learning_Labs/actions/runs/47902793431)
- [Intentional failure demonstration](https://github.com/eyupyahyasuzen73841/Machine_Learning_Labs/actions/runs/47904879777)

### Individual Project – Anatolia AI

AI-based Turkish food recognition application using
MobileNetV3-Small, FastAPI and a web interface.

| Metric | Result |
|---|---:|
| Food categories | 25 |
| Test accuracy | 84.27% |
| Top-3 accuracy | 95.28% |
| Model size | 6.30 MB |
| Mean baseline CPU inference latency | 43.39 ms |
| Local automated API tests | 9/9 |
| Correct web demonstration predictions | 3/3 |
| Local deployment | Working |

### Documentation

- [Lab 10 README](lab10/README.md)
- [Laboratory Report](lab10/report.md)
- [Retraining Policy](lab10/RETRAINING_POLICY.md)
- [Technical Debt Analysis](lab10/TECHNICAL_DEBT.md)
- [Anatolia AI Individual Project](lab10/individual_project/README.md)

Both applications run locally. Public deployment
and further individual model optimization remain
future work.

