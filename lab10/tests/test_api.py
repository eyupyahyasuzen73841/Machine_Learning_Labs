import pytest
from fastapi.testclient import TestClient
from app import app, CLASS_NAMES

@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client

def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_loaded"] is True

def test_valid_prediction(client):
    image = [[0.0] * 28 for _ in range(28)]
    response = client.post("/predict", json={"image": image})

    assert response.status_code == 200

    result = response.json()

    assert 0 <= result["predicted_class"] <= 9
    assert 0 <= result["confidence"] <= 1
    assert len(result["probabilities"]) == 10
    assert all(0 <= p <= 1 for p in result["probabilities"])
    assert sum(result["probabilities"]) == pytest.approx(1.0, abs=1e-5)
    assert result["latency_ms"] >= 0
    assert result["confidence"] == pytest.approx(
        max(result["probabilities"])
    )
    assert result["predicted_class"] == max(
        range(10), key=result["probabilities"].__getitem__
    )
    assert result["class_name"] == CLASS_NAMES[result["predicted_class"]]

def test_invalid_shape(client):
    response = client.post(
        "/predict",
        json={"image": [[0.0] * 10]}
    )
    assert response.status_code == 400

def test_invalid_row_length(client):
    response = client.post(
        "/predict",
        json={"image": [[0.0] * 27 for _ in range(28)]}
    )
    assert response.status_code == 400

@pytest.mark.parametrize("value", [-2.0, 2.0])
def test_invalid_range(client, value):
    response = client.post(
        "/predict",
        json={"image": [[value] * 28 for _ in range(28)]}
    )
    assert response.status_code == 400

def test_missing_image(client):
    response = client.post("/predict", json={})
    assert response.status_code == 400

def test_invalid_data_type(client):
    response = client.post(
        "/predict",
        json={"image": [["abc"] * 28 for _ in range(28)]}
    )
    assert response.status_code == 400

def test_extra_field(client):
    response = client.post(
        "/predict",
        json={
            "image": [[0.0] * 28 for _ in range(28)],
            "unexpected": True
        }
    )
    assert response.status_code == 400

def test_deterministic_prediction(client):
    payload = {"image": [[0.25] * 28 for _ in range(28)]}

    first = client.post("/predict", json=payload).json()
    second = client.post("/predict", json=payload).json()

    assert first["predicted_class"] == second["predicted_class"]
    assert first["probabilities"] == pytest.approx(
        second["probabilities"], abs=1e-6
    )
