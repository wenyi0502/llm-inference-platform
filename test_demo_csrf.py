import pytest
from fastapi.testclient import TestClient

import main
from demo_rate_limit import RateLimiter


AUTH = ("demo", "test-only-password")

ORIGIN = (
    "https://rag-document-assistant-702839360047"
    ".asia-east1.run.app"
)

CSRF_HEADERS = {"X-CSRF-Protection": "1"}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("DEMO_AUTH_ENABLED", "true")
    monkeypatch.setenv("DEMO_QUOTA_BACKEND", "memory")
    monkeypatch.delenv("K_SERVICE", raising=False)
    monkeypatch.setenv("DEMO_PASSWORD", "test-only-password")

    monkeypatch.setattr(
        main, "login_limiter", RateLimiter(10, 60)
    )
    monkeypatch.setattr(
        main, "ai_minute_limiter", RateLimiter(5, 60)
    )
    monkeypatch.setattr(
        main, "ai_daily_limiter", RateLimiter(50, 86400)
    )

    monkeypatch.setattr(
        main.inference,
        "generate_response",
        lambda prompt: "Mock AI response",
    )

    return TestClient(main.app)


def test_unauthenticated_request(client):
    response = client.post("/predict")
    assert response.status_code == 401


@pytest.mark.parametrize("path", [
    "/predict",
    "/documents/extract",
    "/documents/summarize",
    "/documents/ask",
    "/documents/ask-rag",
])
def test_missing_csrf_header(client, path):
    response = client.post(path, auth=AUTH)
    assert response.status_code == 403
    assert response.json()["detail"] == "CSRF validation failed"


def test_invalid_csrf_header(client):
    response = client.post(
        "/predict",
        auth=AUTH,
        headers={"X-CSRF-Protection": "invalid"},
        json={"prompt": "Test"},
    )
    assert response.status_code == 403


@pytest.mark.parametrize("origin", [
    "https://evil.example",
    "null",
    ORIGIN + ".evil.example",
])
def test_untrusted_origin(client, origin):
    response = client.post(
        "/predict",
        auth=AUTH,
        headers={
            **CSRF_HEADERS,
            "Origin": origin,
        },
        json={"prompt": "Test"},
    )
    assert response.status_code == 403


def test_valid_origin(client):
    response = client.post(
        "/predict",
        auth=AUTH,
        headers={
            **CSRF_HEADERS,
            "Origin": ORIGIN,
        },
        json={"prompt": "Test"},
    )
    assert response.status_code == 200


def test_valid_header_without_origin(client):
    response = client.post(
        "/predict",
        auth=AUTH,
        headers=CSRF_HEADERS,
        json={"prompt": "Test"},
    )
    assert response.status_code == 200


def test_health_without_csrf(client):
    assert client.get("/health").status_code == 200


def test_csrf_does_not_consume_quota(client):
    for _ in range(10):
        response = client.post(
            "/predict",
            auth=AUTH,
            json={"prompt": "Test"},
        )
        assert response.status_code == 403

    for _ in range(5):
        response = client.post(
            "/predict",
            auth=AUTH,
            headers=CSRF_HEADERS,
            json={"prompt": "Test"},
        )
        assert response.status_code == 200

    response = client.post(
        "/predict",
        auth=AUTH,
        headers=CSRF_HEADERS,
        json={"prompt": "Test"},
    )
    assert response.status_code == 429
