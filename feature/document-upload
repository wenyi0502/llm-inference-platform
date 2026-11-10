
from io import BytesIO

from fastapi.testclient import TestClient
from pypdf import PdfWriter

from main import app


client = TestClient(app)


def upload_file(filename, content, content_type):
    return client.post(
        "/documents/extract",
        files={
            "file": (
                filename,
                content,
                content_type,
            )
        },
    )


def test_upload_txt_success():
    response = upload_file(
        "hello.txt",
        b"Hello AI Document Assistant",
        "text/plain",
    )

    assert response.status_code == 200

    data = response.json()

    assert data["filename"] == "hello.txt"
    assert data["text"] == "Hello AI Document Assistant"
    assert data["characters"] == 27


def test_upload_pdf_success():
    # Create a valid PDF and add extractable text
    # using a simple PDF content stream.
    from pypdf.generic import (
        DecodedStreamObject,
        NameObject,
    )

    writer = PdfWriter()
    page = writer.add_blank_page(
        width=300,
        height=300,
    )

    stream = DecodedStreamObject()
    stream.set_data(
        b"BT /F1 12 Tf 50 250 Td "
        b"(Hello PDF) Tj ET"
    )

    page[NameObject("/Contents")] = (
        writer._add_object(stream)
    )

    from pypdf.generic import DictionaryObject

    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })

    resources = DictionaryObject({
        NameObject("/Font"): DictionaryObject({
            NameObject("/F1"): writer._add_object(font)
        })
    })

    page[NameObject("/Resources")] = resources

    output = BytesIO()
    writer.write(output)

    response = upload_file(
        "sample.pdf",
        output.getvalue(),
        "application/pdf",
    )

    assert response.status_code == 200
    assert response.json()["filename"] == "sample.pdf"
    assert "Hello PDF" in response.json()["text"]


def test_upload_empty_file():
    response = upload_file(
        "empty.txt",
        b"",
        "text/plain",
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "File is empty"


def test_upload_unsupported_extension():
    response = upload_file(
        "image.jpg",
        b"fake image content",
        "image/jpeg",
    )

    assert response.status_code == 400
    assert (
        response.json()["detail"]
        == "Only PDF and TXT are supported"
    )


def test_upload_file_too_large():
    response = upload_file(
        "large.txt",
        b"a" * (5 * 1024 * 1024 + 1),
        "text/plain",
    )

    assert response.status_code == 400
    assert (
        response.json()["detail"]
        == "File exceeds 5 MB limit"
    )


def test_upload_invalid_utf8():
    response = upload_file(
        "invalid.txt",
        b"\xff\xfe",
        "text/plain",
    )

    assert response.status_code == 400
    assert (
        response.json()["detail"]
        == "TXT must use UTF-8 encoding"
    )


def test_upload_missing_file():
    response = client.post("/documents/extract")

    assert response.status_code == 422
