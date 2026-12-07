from io import BytesIO

import pytest
from PIL import Image
from fastapi.testclient import TestClient

from food_api import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


def test_classes(client):
    response = client.get("/classes")
    assert response.status_code == 200
    assert len(response.json()["classes"]) == 25


def test_model_info(client):
    response = client.get("/model-info")
    assert response.status_code == 200
    assert response.json()["number_of_classes"] == 25


def test_homepage(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Anatolia AI" in response.text


def test_valid_image(client):
    buffer = BytesIO()
    Image.new("RGB", (256, 256)).save(buffer, format="PNG")

    response = client.post(
        "/predict",
        files={
            "file": ("sample.png", buffer.getvalue(), "image/png")
        }
    )

    assert response.status_code == 200

    result = response.json()

    assert len(result["probabilities"]) == 25
    assert len(result["top3"]) == 3
    assert sum(result["probabilities"]) == pytest.approx(1.0, abs=1e-5)
    assert 0 <= result["confidence"] <= 1
    assert result["inference_latency_ms"] >= 0


def test_invalid_image(client):
    response = client.post(
        "/predict",
        files={"file": ("invalid.png", b"invalid", "image/png")}
    )
    assert response.status_code == 400


def test_empty_file(client):
    response = client.post(
        "/predict",
        files={"file": ("empty.png", b"", "image/png")}
    )
    assert response.status_code == 400


def test_missing_file(client):
    response = client.post("/predict")
    assert response.status_code == 422


def test_oversized_file(client):
    response = client.post(
        "/predict",
        files={
            "file": (
                "large.png",
                b"x" * (10 * 1024 * 1024 + 1),
                "image/png"
            )
        }
    )
    assert response.status_code == 413
