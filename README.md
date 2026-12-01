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

### AI-Based Vehicle Fuel Consumption Prediction

The objective of this project is to develop a machine
learning application that predicts vehicle fuel consumption
using vehicle characteristics.

The model uses a Multi-Layer Perceptron (MLP) to solve
a regression problem.

The predicted output is fuel consumption in liters
per 100 kilometers.

### Baseline Model Results

| Metric | Result |
|---|---:|
| R-squared Score | 0.9670 |
| Mean Absolute Error | 0.32075 L/100 km |
| Model Size | Approximately 1.06 MB |
| Mean Inference Latency | Approximately 0.0283 ms |

These results represent the initial baseline model.

Inference latency excludes preprocessing and
application interface overhead.

### Planned Application Features

- AI-based fuel consumption prediction
- Vehicle information input
- Vehicle comparison
- Fuel cost calculation
- Interactive web interface
- Model performance visualization

### Project Progress

- [x] Project topic selection
- [x] Project proposal preparation
- [x] Dataset preparation
- [x] Baseline model training
- [x] Initial performance evaluation
- [ ] Model optimization
- [ ] Web application development
- [ ] Application testing
- [ ] Final project evaluation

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