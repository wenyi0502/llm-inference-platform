
from unittest.mock import patch

from fastapi.testclient import TestClient
from main import app


client = TestClient(app)


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@patch("main.inference.generate_response")
def test_predict(mock_generate):
    mock_generate.return_value = "Hello from Gemini"

    response = client.post(
        "/predict",
        json={"prompt": "Hello AI"},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["prompt"] == "Hello AI"
    assert data["response"] == "Hello from Gemini"

    mock_generate.assert_called_once_with(
        "Hello AI"
    )


def test_predict_missing_prompt():
    response = client.post(
        "/predict",
        json={},
    )

    assert response.status_code == 422


@patch("main.inference.generate_response")
def test_predict_latency(mock_generate):
    mock_generate.return_value = "Test response"

    response = client.post(
        "/predict",
        json={"prompt": "Test latency"},
    )

    assert response.status_code == 200

    data = response.json()

    assert "latency_ms" in data
    assert isinstance(
        data["latency_ms"],
        (int, float),
    )
    assert data["latency_ms"] >= 0


@patch("main.inference.generate_response")
def test_inference_unavailable(mock_generate):
    mock_generate.side_effect = RuntimeError(
        "API key missing"
    )

    response = client.post(
        "/predict",
        json={"prompt": "Hello"},
    )

    assert response.status_code == 503
    assert response.json() == {
        "detail": "AI inference unavailable"
    }


@patch("main.inference.generate_response")
def test_provider_failure(mock_generate):
    mock_generate.side_effect = Exception(
        "Provider error"
    )

    response = client.post(
        "/predict",
        json={"prompt": "Hello"},
    )

    assert response.status_code == 502
    assert response.json() == {
        "detail": "AI provider request failed"
    }
