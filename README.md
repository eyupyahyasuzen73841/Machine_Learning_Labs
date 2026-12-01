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
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- MLflow
- ONNX
- ONNX Runtime
- CodeCarbon
- YAML
- Git and GitHub
- Visual Studio Code
- Jupyter Notebook

## Individual Project

### AI-Based Traditional Turkish Food Recognition

**Application Name:** Anatolia AI

The objective of this project is to develop an
AI-based application that recognizes traditional
Turkish dishes from photos.

The project aims to introduce Turkish cuisine,
traditional recipes and cultural heritage to
people from different countries.

### Dataset

The proposed dataset is TurkishFoods-25.

| Dataset Information | Value |
|---|---:|
| Total images | 11,461 |
| Food categories | 25 |
| Training images | 9,168 |
| Validation images | 1,146 |
| Test images | 1,147 |

[Dataset Source](https://huggingface.co/datasets/yunusserhat/TurkishFoods-25)

### Proposed Method

- Convolutional Neural Network (CNN)
- MobileNetV3-Small
- PyTorch
- Image classification
- Cross-entropy loss
- Adam optimizer
- Transfer learning
- INT8 quantization
- ONNX export
- Streamlit web application

### Target Performance

| Metric | Target |
|---|---|
| Test accuracy | >= 85% |
| Baseline model size | <= 10 MB |
| Optimized model size | <= 5 MB |
| CPU inference latency | <= 100 ms |
| Supported food categories | 25 |

These values are proposed targets, not measured
results. Inference latency refers to model
inference only.

### Planned Application Features

- AI-based Turkish food recognition
- Image upload and camera input
- Prediction confidence
- Top three predictions
- Traditional ingredients
- Recipe information
- Cultural and regional information
- Turkish and English language support
- Model performance visualization

### Expected Results

A functional AI-based web application that
recognizes 25 traditional Turkish dishes
and introduces Turkish food culture.

The optimized model is expected to provide
a balance between accuracy, model size
and inference speed.

### Project Progress

- [x] New project topic selection
- [x] Updated project proposal preparation
- [x] Dataset selection
- [ ] Instructor approval
- [ ] Dataset preparation and validation
- [ ] Baseline model training
- [ ] Initial performance evaluation
- [ ] Model optimization
- [ ] ONNX export
- [ ] Web application development
- [ ] Application testing
- [ ] Final project evaluation

### Project Proposal

[Individual Project Proposal (PDF)](Individual_Project_Proposal_73841.pdf)

## Laboratory Progress

All nine laboratory assignments have been completed.

Individual project development is currently in progress.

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
├── lab09/
├── .gitignore
├── README.md
└── requirements.txt
```

## Installation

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

## Learning Objectives

- Understanding machine learning fundamentals
- Building neural networks
- Preparing and processing datasets
- Improving training efficiency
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