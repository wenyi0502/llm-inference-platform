from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

import main
import inference


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("DEMO_AUTH_ENABLED", "false")
    monkeypatch.delenv("K_SERVICE", raising=False)

    generate = Mock(return_value="Mock AI response")

    monkeypatch.setattr(
        main.inference,
        "generate_response",
        generate,
    )

    return TestClient(main.app), generate


@pytest.mark.parametrize(
    "length, expected_status",
    [
        (3999, 200),
        (4000, 200),
        (4001, 400),
        (10000, 400),
    ],
)
def test_prompt_length(client, length, expected_status):
    http, generate = client

    response = http.post(
        "/predict",
        json={"prompt": "a" * length},
    )

    assert response.status_code == expected_status

    if expected_status == 200:
        generate.assert_called_once()
    else:
        generate.assert_not_called()
        assert response.json()["detail"] == (
            "Prompt exceeds 4000 characters"
        )


@pytest.mark.parametrize(
    "path",
    [
        "/documents/ask",
        "/documents/ask-rag",
    ],
)
@pytest.mark.parametrize(
    "length, expected_status",
    [
        (999, 200),
        (1000, 200),
        (1001, 400),
        (5000, 400),
    ],
)
def test_question_length(
    client, path, length, expected_status
):
    http, generate = client

    question = "FastAPI " + "a" * (length - 8)

    assert len(question) == length

    response = http.post(
        path,
        files={
            "file": (
                "test.txt",
                b"FastAPI is a Python web framework.",
                "text/plain",
            )
        },
        data={"question": question},
    )

    assert response.status_code == expected_status

    if expected_status == 200:
        generate.assert_called_once()
    else:
        generate.assert_not_called()
        assert response.json()["detail"] == (
            "Question exceeds 1000 characters"
        )


def test_gemini_output_token_limit(monkeypatch):
    monkeypatch.setenv(
        "GEMINI_API_KEY",
        "test-only-key",
    )

    factory = Mock()
    sdk_client = factory.return_value
    sdk_client.__enter__ = Mock(
        return_value=sdk_client
    )
    sdk_client.__exit__ = Mock(
        return_value=False
    )

    generate = sdk_client.models.generate_content
    generate.return_value.text = "Mock response"

    monkeypatch.setattr(
        inference.genai,
        "Client",
        factory,
    )

    result = inference.generate_response("Test prompt")

    assert result == "Mock response"

    generate.assert_called_once()

    config = generate.call_args.kwargs["config"]

    assert config.max_output_tokens == 2048
