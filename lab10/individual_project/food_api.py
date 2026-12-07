from contextlib import asynccontextmanager
from io import BytesIO
from time import perf_counter

from fastapi import FastAPI, File, UploadFile, HTTPException
from PIL import Image, UnidentifiedImageError

from inference import (
    load_model,
    predict_image,
    CLASSES,
    METRICS
)

MAX_FILE_SIZE = 10 * 1024 * 1024
MAX_PIXELS = 25_000_000


@asynccontextmanager
async def lifespan(app: FastAPI):

    app.state.model = load_model()

    print("Anatolia AI model loaded successfully.")

    yield

    app.state.model = None


app = FastAPI(
    title="Anatolia AI",
    description=(
        "AI-Based Turkish Food Recognition System "
        "- Eyup Yahya Suzen (73841)"
    ),
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "project": "Anatolia AI",
        "architecture": "MobileNetV3-Small",
        "precision": "FP32",
        "device": "CPU",
        "number_of_classes": len(CLASSES),
        "model_loaded": app.state.model is not None
    }


@app.get("/classes")
def get_classes():

    return {
        "total_classes": len(CLASSES),
        "classes": CLASSES
    }


@app.get("/model-info")
def model_info():

    return METRICS


@app.post("/predict")
def predict(file: UploadFile = File(...)):

    start = perf_counter()

    contents = file.file.read(MAX_FILE_SIZE + 1)

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="Empty file."
        )

    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Maximum file size is 10 MB."
        )

    try:

        with Image.open(BytesIO(contents)) as uploaded:

            if uploaded.format not in ["JPEG", "PNG"]:
                raise HTTPException(
                    status_code=400,
                    detail="Only JPG, JPEG and PNG are supported."
                )

            if uploaded.width * uploaded.height > MAX_PIXELS:
                raise HTTPException(
                    status_code=400,
                    detail="Image resolution is too large."
                )

            image = uploaded.convert("RGB")

    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        Image.DecompressionBombError
    ):

        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image."
        )

    result = predict_image(
        app.state.model,
        image
    )

    result["total_processing_ms"] = round(
        (perf_counter() - start) * 1000,
        4
    )

    return result


from pathlib import Path
from fastapi.responses import FileResponse


@app.get("/", include_in_schema=False)
def homepage():
    return FileResponse(
        Path(__file__).resolve().parent / "static/index.html"
    )
