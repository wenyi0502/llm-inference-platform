from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

import main


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv(
        "K_SERVICE",
        "rag-document-assistant",
    )
    monkeypatch.setenv(
        "DEMO_AUTH_ENABLED",
        "true",
    )
    monkeypatch.setenv(
        "DEMO_PASSWORD",
        "test-only-password",
    )

    quota = Mock(return_value=True)
    generate = Mock(return_value="Mock response")

    monkeypatch.setattr(
        main, "allow_daily_request", quota
    )
    monkeypatch.setattr(
        main.inference, "generate_response", generate
    )

    return TestClient(main.app), quota, generate


@pytest.mark.parametrize(
    "value",
    [None, "false", "", "invalid"],
)
def test_invalid_auth_config(
    client, monkeypatch, value
):
    http, quota, generate = client

    if value is None:
        monkeypatch.delenv(
            "DEMO_AUTH_ENABLED", raising=False
        )
    else:
        monkeypatch.setenv(
            "DEMO_AUTH_ENABLED", value
        )

    response = http.post(
        "/predict",
        json={"prompt": "Test"},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "Demo authentication unavailable"
    )

    quota.assert_not_called()
    generate.assert_not_called()


@pytest.mark.parametrize(
    "password",
    [None, "", "   "],
)
def test_missing_password(
    client, monkeypatch, password
):
    http, quota, generate = client

    if password is None:
        monkeypatch.delenv(
            "DEMO_PASSWORD", raising=False
        )
    else:
        monkeypatch.setenv(
            "DEMO_PASSWORD", password
        )

    response = http.post(
        "/predict",
        json={"prompt": "Test"},
    )

    assert response.status_code == 503

    quota.assert_not_called()
    generate.assert_not_called()


def test_health_with_invalid_config(
    client, monkeypatch
):
    http, quota, generate = client

    monkeypatch.delenv(
        "DEMO_AUTH_ENABLED", raising=False
    )
    monkeypatch.delenv(
        "DEMO_PASSWORD", raising=False
    )

    assert http.get("/health").status_code == 200

    quota.assert_not_called()
    generate.assert_not_called()


def test_valid_demo_config(client):
    http, quota, generate = client

    response = http.get(
        "/",
        auth=("demo", "test-only-password"),
    )

    assert response.status_code == 200

    quota.assert_not_called()
    generate.assert_not_called()


@pytest.mark.parametrize(
    "service",
    [None, "llm-inference-platform"],
)
def test_non_demo_service(
    client, monkeypatch, service
):
    http, quota, generate = client

    if service is None:
        monkeypatch.delenv(
            "K_SERVICE", raising=False
        )
    else:
        monkeypatch.setenv(
            "K_SERVICE", service
        )

    monkeypatch.setenv(
        "DEMO_AUTH_ENABLED", "false"
    )

    response = http.post(
        "/predict",
        json={"prompt": "Test"},
    )

    assert response.status_code == 200

    quota.assert_not_called()
    generate.assert_called_once()
