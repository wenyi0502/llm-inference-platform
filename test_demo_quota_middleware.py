from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

import main
from demo_quota import QuotaUnavailableError
from demo_rate_limit import RateLimiter


AUTH = ("demo", "test-only-password")
HEADERS = {"X-CSRF-Protection": "1"}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("DEMO_AUTH_ENABLED", "true")
    monkeypatch.setenv("DEMO_PASSWORD", "test-only-password")
    monkeypatch.setenv("DEMO_QUOTA_BACKEND", "firestore")
    monkeypatch.delenv("K_SERVICE", raising=False)

    monkeypatch.setattr(
        main, "login_limiter", RateLimiter(10, 60)
    )
    monkeypatch.setattr(
        main, "ai_minute_limiter", RateLimiter(5, 60)
    )
    monkeypatch.setattr(
        main, "ai_daily_limiter", RateLimiter(50, 86400)
    )

    quota = Mock(return_value=True)
    inference = Mock(return_value="Mock AI response")

    monkeypatch.setattr(
        main, "allow_daily_request", quota
    )
    monkeypatch.setattr(
        main.inference, "generate_response", inference
    )

    return TestClient(main.app), quota, inference


def predict(client):
    return client.post(
        "/predict",
        auth=AUTH,
        headers=HEADERS,
        json={"prompt": "What is FastAPI?"},
    )


def test_quota_allowed(client):
    http, quota, inference = client

    response = predict(http)

    assert response.status_code == 200
    quota.assert_called_once()
    inference.assert_called_once()


def test_quota_exhausted(client):
    http, quota, inference = client
    quota.return_value = False

    response = predict(http)

    assert response.status_code == 429
    quota.assert_called_once()
    inference.assert_not_called()


def test_quota_unavailable(client):
    http, quota, inference = client

    quota.side_effect = QuotaUnavailableError(
        "Daily quota service unavailable"
    )

    response = predict(http)

    assert response.status_code == 503
    quota.assert_called_once()
    inference.assert_not_called()


def test_cloud_run_memory_backend(client, monkeypatch):
    http, quota, inference = client

    monkeypatch.setenv("K_SERVICE", "rag-document-assistant")
    monkeypatch.setenv("DEMO_QUOTA_BACKEND", "memory")

    response = predict(http)

    assert response.status_code == 503
    quota.assert_not_called()
    inference.assert_not_called()


def test_invalid_backend(client, monkeypatch):
    http, quota, inference = client

    monkeypatch.setenv("DEMO_QUOTA_BACKEND", "invalid")

    response = predict(http)

    assert response.status_code == 503
    quota.assert_not_called()
    inference.assert_not_called()


def test_unauthenticated_request(client):
    http, quota, inference = client

    response = http.post(
        "/predict",
        headers=HEADERS,
        json={"prompt": "Test"},
    )

    assert response.status_code == 401
    quota.assert_not_called()
    inference.assert_not_called()


def test_csrf_rejected_before_quota(client):
    http, quota, inference = client

    response = http.post(
        "/predict",
        auth=AUTH,
        json={"prompt": "Test"},
    )

    assert response.status_code == 403
    quota.assert_not_called()
    inference.assert_not_called()


def test_minute_limit_before_daily_quota(client):
    http, quota, inference = client

    for _ in range(5):
        assert predict(http).status_code == 200

    response = predict(http)

    assert response.status_code == 429
    assert quota.call_count == 5
    assert inference.call_count == 5


def test_health_without_quota(client):
    http, quota, inference = client

    response = http.get("/health")

    assert response.status_code == 200
    quota.assert_not_called()
    inference.assert_not_called()


@pytest.mark.parametrize(
    "path",
    [
        "/documents/summarize",
        "/documents/ask",
        "/documents/ask-rag",
    ],
)
def test_document_endpoints_quota_exhausted(client, path):
    http, quota, inference = client
    quota.return_value = False

    response = http.post(
        path,
        auth=AUTH,
        headers=HEADERS,
    )

    assert response.status_code == 429
    quota.assert_called_once()
    inference.assert_not_called()
