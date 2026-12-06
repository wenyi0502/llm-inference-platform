from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

import main
import demo_rate_limit
from demo_rate_limit import RateLimiter


def test_request_limit():
    limiter = RateLimiter(5, 60)
    assert all(limiter.allow() for _ in range(5))
    assert not limiter.allow()


def test_window_reset(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(
        demo_rate_limit.time,
        "monotonic",
        lambda: clock[0],
    )

    limiter = RateLimiter(2, 60)

    assert limiter.allow()
    assert limiter.allow()
    assert not limiter.allow()

    clock[0] += 60

    assert limiter.allow()


def test_concurrent_requests():
    limiter = RateLimiter(5, 60)

    with ThreadPoolExecutor(max_workers=20) as pool:
        results = list(
            pool.map(lambda _: limiter.allow(), range(100))
        )

    assert sum(results) == 5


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

    return TestClient(
        main.app,
        headers={"X-CSRF-Protection": "1"},
    )


def test_login_rate_limit(client):
    for _ in range(10):
        assert client.get("/").status_code == 401

    assert client.get("/").status_code == 429


def test_ai_minute_limit(client):
    for _ in range(5):
        response = client.post(
            "/predict",
            json={"prompt": "Test"},
            auth=("demo", "test-only-password"),
        )
        assert response.status_code == 200

    response = client.post(
        "/predict",
        json={"prompt": "Test"},
        auth=("demo", "test-only-password"),
    )

    assert response.status_code == 429


def test_ai_daily_limit(client, monkeypatch):
    monkeypatch.setattr(
        main, "ai_minute_limiter", RateLimiter(100, 60)
    )

    for _ in range(50):
        response = client.post(
            "/predict",
            json={"prompt": "Test"},
            auth=("demo", "test-only-password"),
        )
        assert response.status_code == 200

    response = client.post(
        "/predict",
        json={"prompt": "Test"},
        auth=("demo", "test-only-password"),
    )

    assert response.status_code == 429


def test_health_not_rate_limited(client):
    for _ in range(20):
        assert client.get("/health").status_code == 200
