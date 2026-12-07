# Anatolia AI – Turkish Food Recognition

## Student Information

- Name: Eyup Yahya Suzen
- Student ID: 73841
- University: Vistula University
- Course: Machine Learning
- Milestone: Lab 10 – Deployment and MLOps
- Version: 1.0.0

## Project Overview

Anatolia AI is an artificial intelligence application
designed to recognize 25 traditional Turkish foods
from images.

The system combines a trained deep learning model,
a FastAPI REST service and a browser-based interface.

Users can upload a food image and receive the predicted
food category, confidence score, top three predictions
and inference latency.

## Technologies

- Python 3.11
- PyTorch
- Torchvision
- MobileNetV3-Small
- FastAPI
- Uvicorn
- HTML, CSS and JavaScript
- Pillow
- Pytest

## Dataset

Dataset: TurkishFoods-25

Source:
https://huggingface.co/datasets/yunusserhat/TurkishFoods-25

After data cleaning:

| Split | Images |
|---|---:|
| Training | 9078 |
| Validation | 1143 |
| Testing | 1144 |
| Total | 11365 |

The model supports 25 traditional Turkish food categories.

## Model Architecture

- Architecture: MobileNetV3-Small
- Training method: Transfer learning
- Precision: FP32
- Parameters: 1543481
- Selected epoch: 10
- Input: RGB image, 224 x 224 pixels
- Output: 25 class probabilities
- Deployment device: CPU

Evaluation preprocessing:

1. Convert image to RGB.
2. Resize to 256 pixels.
3. Apply a 224 x 224 center crop.
4. Convert to tensor.
5. Apply ImageNet normalization.

The deployed model reuses the trained Lab 8 checkpoint.
No additional training was required for this milestone.

## Model Performance

| Metric | Result |
|---|---:|
| Test accuracy | 84.27% |
| Top-3 accuracy | 95.28% |
| Macro F1-score | 84.01% |
| Test samples | 1144 |
| Correct predictions | 964 |
| Incorrect predictions | 180 |
| Model size | 6.30 MB |
| Mean CPU inference latency | 43.39 ms |
| Median CPU inference latency | 40.83 ms |
| P95 CPU inference latency | 53.42 ms |
| P99 CPU inference latency | 84.24 ms |

Detailed metrics are available in [metrics.json](metrics.json).

## Deployment Architecture

```text
Food Image Upload
        |
        v
FastAPI REST Service
        |
        v
Image Validation and Preprocessing
        |
        v
MobileNetV3-Small
        |
        v
Softmax Probabilities
        |
        v
Top-3 Predictions
        |
        v
Web User Interface
```

The model is loaded once during application startup.

## Application Features

- Image upload and preview
- JPG, JPEG and PNG support
- Maximum file size of 10 MiB
- Recognition of 25 food categories
- Top-3 predictions
- Confidence visualization
- Inference latency measurement
- Total processing time measurement
- Invalid image handling
- Interactive API documentation
- Model health monitoring

## Installation

Clone the repository:

```bash
git clone https://github.com/eyupyahyasuzen73841/Machine_Learning_Labs.git
cd Machine_Learning_Labs/lab10/individual_project
```

Create a Python virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Running the Application

```bash
python -m uvicorn food_api:app --host 127.0.0.1 --port 8001
```

Open the application:

http://127.0.0.1:8001/

API documentation:

http://127.0.0.1:8001/docs

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | / | Web interface |
| GET | /health | Model health status |
| GET | /classes | Supported food categories |
| GET | /model-info | Evaluation metrics |
| POST | /predict | Image classification |

Example API request:

```bash
curl -X POST http://127.0.0.1:8001/predict \
  -F "file=@baklava.jpeg"
```

The example requires a local image named baklava.jpeg.

## Web Demonstration

Three food photographs were uploaded through the
web interface to demonstrate the deployed prototype.

| Food | Prediction | Confidence | Inference | Total Processing |
|---|---|---:|---:|---:|
| Manti | Manti | 99.96% | 65.25 ms | 148.92 ms |
| Baklava | Baklava | 99.98% | 62.55 ms | 76.31 ms |
| Lahmacun | Lahmacun | 99.51% | 59.11 ms | 78.80 ms |

All three demonstration images were correctly classified.

- Correct predictions: 3/3
- Mean confidence: 99.82%
- Mean inference latency: 62.30 ms
- Mean total processing time: 101.34 ms

These results demonstrate application functionality.
They do not replace the formal test dataset evaluation.
The independence of these images from the training
dataset has not been verified.

Results:
[web_demo_results.csv](results/web_demo_results.csv)

## Automated Testing

Run the tests:

```bash
python -m pytest tests/ -v
```

| Test | Result |
|---|---|
| Health endpoint | PASSED |
| Supported classes | PASSED |
| Model information | PASSED |
| Homepage | PASSED |
| Valid image | PASSED |
| Invalid image | PASSED |
| Empty file | PASSED |
| Missing file | PASSED |
| Oversized file | PASSED |

Local test result: 9 passed, 1 warning in 3.71 seconds.

Test report:
[api_tests.xml](results/api_tests.xml)

## Project Structure

```text
individual_project/
├── checkpoints/
│   └── food_baseline.pt
├── results/
│   ├── api_tests.xml
│   └── web_demo_results.csv
├── static/
│   └── index.html
├── tests/
│   └── test_food_api.py
├── food_api.py
├── food_model.py
├── inference.py
├── metrics.json
├── preprocessing_config.json
├── requirements.txt
└── README.md
```

## Project Targets

| Target | Result | Status |
|---|---:|---|
| Test accuracy >= 85% | 84.27% | Not met |
| Baseline model size <= 10 MB | 6.30 MB | Met |
| Mean CPU inference <= 100 ms | 43.39 ms | Met |
| Working local prototype | Available | Met |

## Limitations

- Recognition is limited to 25 supported food categories.
- Predictions may be incorrect for unfamiliar dishes.
- Confidence scores do not guarantee correctness.
- The accuracy target of 85% has not yet been reached.
- The application currently uses the FP32 baseline.
- Public cloud deployment has not been implemented.
- The application is an academic local prototype.

## Future Work

- Improve classification accuracy.
- Evaluate quantization and ONNX optimization.
- Reduce model size towards the 5 MB optimized target.
- Improve robustness to unfamiliar images.
- Add production monitoring for the food recognition API.
- Deploy the application to a public hosting environment.

## Conclusion

The Lab 10 milestone demonstrates the successful
integration of a trained machine learning model
with a REST API and a browser-based application.

Anatolia AI can accept food images, generate predictions
and display confidence scores and latency measurements.

All nine local automated API tests passed, and all
three selected demonstration images were classified
correctly.

## Author

Eyup Yahya Suzen
Student ID: 73841
Vistula University
2026

## Application Screenshots

[Full Screenshot Gallery](screenshots/README.md)

### Homepage

![Anatolia AI Homepage](screenshots/web_interface/homepage.png)

### Manti Recognition

![Manti Prediction](screenshots/predictions/manti_prediction.png)

### Baklava Recognition

![Baklava Prediction](screenshots/predictions/baklava_prediction.png)

### Lahmacun Recognition

![Lahmacun Prediction](screenshots/predictions/lahmacun_prediction.png)

### Final CI Testing

All nine automated Anatolia AI tests passed on GitHub Actions.

![API Tests](screenshots/api_testing/final_ci_9_tests_passed.png)
