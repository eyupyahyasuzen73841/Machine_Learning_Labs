from typing import Annotated
from pydantic import BaseModel, Field, ConfigDict

Pixel = Annotated[
    float,
    Field(ge=-1.0, le=1.0, allow_inf_nan=False)
]

ImageRow = Annotated[
    list[Pixel],
    Field(min_length=28, max_length=28)
]

Probability = Annotated[
    float,
    Field(ge=0.0, le=1.0, allow_inf_nan=False)
]

class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    image: list[ImageRow] = Field(
        min_length=28,
        max_length=28
    )

class PredictionResponse(BaseModel):
    predicted_class: int = Field(ge=0, le=9)
    class_name: str
    confidence: Probability

    probabilities: list[Probability] = Field(
        min_length=10,
        max_length=10
    )

    latency_ms: float = Field(ge=0)

class HealthResponse(BaseModel):
    status: str
    model: str
    device: str
    model_loaded: bool
