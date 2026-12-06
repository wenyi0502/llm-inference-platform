import pytest

from fastapi.testclient import TestClient
import main
from main import app
from demo_rate_limit import RateLimiter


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

    return TestClient(app)


def test_home_requires_auth(client):
    response = client.get("/")
    assert response.status_code == 401
    assert "Basic" in response.headers["WWW-Authenticate"]


def test_wrong_password(client):
    response = client.get("/", auth=("demo", "wrong"))
    assert response.status_code == 401


def test_wrong_username(client):
    response = client.get(
        "/", auth=("admin", "test-only-password")
    )
    assert response.status_code == 401


def test_invalid_header(client):
    response = client.get(
        "/", headers={"Authorization": "Basic !!!"}
    )
    assert response.status_code == 401


def test_valid_credentials(client):
    response = client.get(
        "/", auth=("demo", "test-only-password")
    )
    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"


def test_health_is_public(client):
    assert client.get("/health").status_code == 200


@pytest.mark.parametrize("path", [
    "/predict",
    "/documents/extract",
    "/documents/summarize",
    "/documents/ask",
    "/documents/ask-rag",
])
def test_api_requires_auth(client, path):
    assert client.post(path).status_code == 401


@pytest.mark.parametrize("path", [
    "/docs",
    "/redoc",
    "/openapi.json",
])
def test_api_docs_require_auth(client, path):
    assert client.get(path).status_code == 401


def test_missing_password(client, monkeypatch):
    monkeypatch.delenv("DEMO_PASSWORD", raising=False)
    response = client.get(
        "/", auth=("demo", "test-only-password")
    )
    assert response.status_code == 401
