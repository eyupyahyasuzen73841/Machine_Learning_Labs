from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter

import torch

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from model import TeacherCNN
from monitoring import get_input_hash, log_request
from schemas import (
    PredictionRequest,
    PredictionResponse,
    HealthResponse
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "checkpoints/baseline_fp32.pt"

CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
]

def load_model():
    torch.set_num_threads(1)

    model = TeacherCNN()

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    if "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]

    model.load_state_dict(checkpoint)
    model.eval()

    with torch.inference_mode():
        for _ in range(10):
            model(torch.zeros(1, 1, 28, 28))

    return model

def preprocess(image):
    return torch.tensor(
        image,
        dtype=torch.float32
    ).reshape(1, 1, 28, 28)

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = load_model()
    print("TeacherCNN loaded successfully.")
    yield
    del app.state.model

app = FastAPI(
    title="Fashion-MNIST Inference API",
    description="Machine Learning Lab 10 - Eyup Yahya Suzen (73841)",
    version="1.0.0",
    lifespan=lifespan
)


@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    start = perf_counter()
    status_code = 500

    try:
        response = await call_next(request)
        status_code = response.status_code
        return response

    finally:
        log_request(
            endpoint=request.url.path,
            method=request.method,
            status_code=status_code,
            latency_ms=(perf_counter() - start) * 1000,
            input_hash=getattr(request.state, "input_hash", None),
            prediction=getattr(request.state, "prediction", None),
            confidence=getattr(request.state, "confidence", None),
            input_mean=getattr(request.state, "input_mean", None)
        )

@app.exception_handler(RequestValidationError)
async def validation_error_handler(
    request: Request,
    exc: RequestValidationError
):
    errors = [
        {
            "location": list(error["loc"]),
            "message": error["msg"]
        }
        for error in exc.errors()
    ]

    return JSONResponse(
        status_code=400,
        content={
            "error": "Invalid input",
            "details": errors
        }
    )

@app.get("/health", response_model=HealthResponse)
def health(request: Request):
    return {
        "status": "healthy",
        "model": "TeacherCNN",
        "device": "CPU",
        "model_loaded": hasattr(request.app.state, "model")
    }

@app.post("/predict", response_model=PredictionResponse)
def predict(data: PredictionRequest, request: Request):
    start = perf_counter()

    tensor = preprocess(data.image)
    request.state.input_hash = get_input_hash(tensor)
    request.state.input_mean = float(tensor.mean())

    with torch.inference_mode():
        logits = request.app.state.model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0]

    predicted_class = int(probabilities.argmax())
    request.state.prediction = predicted_class
    request.state.confidence = float(probabilities.max())
    latency_ms = (perf_counter() - start) * 1000

    return {
        "predicted_class": predicted_class,
        "class_name": CLASS_NAMES[predicted_class],
        "confidence": float(probabilities.max()),
        "probabilities": probabilities.tolist(),
        "latency_ms": latency_ms
    }
