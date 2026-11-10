
from io import BytesIO

from pypdf import PdfReader


MAX_FILE_SIZE = 5 * 1024 * 1024
MAX_TEXT_LENGTH = 100_000


class DocumentError(Exception):
    pass


def extract_document(
    filename: str,
    content: bytes,
) -> str:
    if len(content) > MAX_FILE_SIZE:
        raise DocumentError(
            "File exceeds 5 MB limit"
        )

    if not content:
        raise DocumentError("File is empty")

    extension = filename.lower().rsplit(".", 1)[-1]

    if extension == "txt":
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError:
            raise DocumentError(
                "TXT must use UTF-8 encoding"
            )

    elif extension == "pdf":
        try:
            reader = PdfReader(BytesIO(content))

            if reader.is_encrypted:
                raise DocumentError(
                    "Encrypted PDF is not supported"
                )

            text = "\n".join(
                page.extract_text() or ""
                for page in reader.pages
            )

        except DocumentError:
            raise
        except Exception:
            raise DocumentError(
                "Unable to read PDF"
            )

    else:
        raise DocumentError(
            "Only PDF and TXT are supported"
        )

    text = text.strip()

    if not text:
        raise DocumentError(
            "No extractable text found"
        )

    if len(text) > MAX_TEXT_LENGTH:
        raise DocumentError(
            "Extracted text exceeds 100000 characters"
        )

    return text
