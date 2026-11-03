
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
    assert response.json() == {
        "prompt": "Hello AI",
        "response": "Demo response: Hello AI",
    }


def test_predict_missing_prompt():
    response = client.post("/predict", json={})
    assert response.status_code == 422
