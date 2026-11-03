
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict():
    response = client.post(
        "/predict",
        json={"prompt": "Hello AI"},
    )

    assert response.status_code == 200

    data = response.json()
    assert data["prompt"] == "Hello AI"
    assert data["response"] == "Demo response: Hello AI"


def test_predict_missing_prompt():
    response = client.post("/predict", json={})
    assert response.status_code == 422


def test_predict_latency():
    response = client.post(
        "/predict",
        json={"prompt": "Test latency"},
    )

    assert response.status_code == 200

    data = response.json()
    assert "latency_ms" in data
    assert isinstance(data["latency_ms"], (int, float))
    assert data["latency_ms"] >= 0
