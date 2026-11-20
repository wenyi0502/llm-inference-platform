
from dataclasses import dataclass


@dataclass
class TextChunk:
    chunk_id: int
    text: str
    start: int
    end: int


def chunk_text(
    text: str,
    chunk_size: int = 1000,
    overlap: int = 200,
) -> list[TextChunk]:
    """Split text into overlapping chunks."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid overlap")

    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        chunks.append(
            TextChunk(
                chunk_id=len(chunks),
                text=text[start:end],
                start=start,
                end=end,
            )
        )

        if end == len(text):
            break

        start = end - overlap

    return chunks
