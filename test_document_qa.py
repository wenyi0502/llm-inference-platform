
from unittest.mock import patch

from fastapi.testclient import TestClient

from main import app


client = TestClient(app)


def test_ask_document_success():
    """Test successful document question answering."""

    with patch(
        "main.inference.generate_response",
        return_value="The project uses FastAPI and Gemini.",
    ) as mock_generate:

        response = client.post(
            "/documents/ask",
            files={
                "file": (
                    "sample.txt",
                    b"The project uses FastAPI and Gemini.",
                    "text/plain",
                )
            },
            data={
                "question": "Which technologies are used?"
            },
        )

    assert response.status_code == 200

    data = response.json()

    assert data["filename"] == "sample.txt"
    assert data["question"] == "Which technologies are used?"
    assert data["answer"] == (
        "The project uses FastAPI and Gemini."
    )
    assert isinstance(data["latency_ms"], (int, float))
    assert data["latency_ms"] >= 0

    mock_generate.assert_called_once()

    prompt = mock_generate.call_args.args[0]

    assert "FastAPI and Gemini" in prompt
    assert "Which technologies are used?" in prompt


def test_ask_document_empty_question():
    """Reject questions containing only whitespace."""

    with patch(
        "main.inference.generate_response"
    ) as mock_generate:

        response = client.post(
            "/documents/ask",
            files={
                "file": (
                    "sample.txt",
                    b"Sample document content.",
                    "text/plain",
                )
            },
            data={"question": "   "},
        )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "Question cannot be empty"
    )

    mock_generate.assert_not_called()


def test_ask_document_unsupported_file():
    """Reject unsupported document formats."""

    with patch(
        "main.inference.generate_response"
    ) as mock_generate:

        response = client.post(
            "/documents/ask",
            files={
                "file": (
                    "sample.csv",
                    b"name,value\nexample,123",
                    "text/csv",
                )
            },
            data={"question": "What is in the file?"},
        )

    assert response.status_code == 400
    mock_generate.assert_not_called()


def test_ask_document_missing_question():
    """Require a question in the form data."""

    response = client.post(
        "/documents/ask",
        files={
            "file": (
                "sample.txt",
                b"Sample document content.",
                "text/plain",
            )
        },
    )

    assert response.status_code == 422


def test_ask_document_ai_unavailable():
    """Return 503 when AI inference is unavailable."""

    with patch(
        "main.inference.generate_response",
        side_effect=RuntimeError("AI unavailable"),
    ):

        response = client.post(
            "/documents/ask",
            files={
                "file": (
                    "sample.txt",
                    b"Sample document content.",
                    "text/plain",
                )
            },
            data={"question": "Summarize the document."},
        )

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "AI inference unavailable"
    )


def test_ask_document_provider_error():
    """Return 502 when the AI provider fails."""

    with patch(
        "main.inference.generate_response",
        side_effect=ValueError("Provider error"),
    ):

        response = client.post(
            "/documents/ask",
            files={
                "file": (
                    "sample.txt",
                    b"Sample document content.",
                    "text/plain",
                )
            },
            data={"question": "What is the main topic?"},
        )

    assert response.status_code == 502
    assert response.json()["detail"] == (
        "AI provider request failed"
    )


def test_ask_document_file_too_large():
    """Reject files exceeding the configured size limit."""

    from document_service import MAX_FILE_SIZE

    with patch(
        "main.inference.generate_response"
    ) as mock_generate:

        response = client.post(
            "/documents/ask",
            files={
                "file": (
                    "large.txt",
                    b"A" * (MAX_FILE_SIZE + 1),
                    "text/plain",
                )
            },
            data={"question": "What is in this document?"},
        )

    assert response.status_code == 400
    mock_generate.assert_not_called()
