"""Text cleaning and overlapping chunking for official drug label sections."""
import re

_HTML_TAG = re.compile(r"<[^>]+>")
_MULTI_SPACE = re.compile(r"\s+")
_NON_PRINTABLE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def clean_text(text: str) -> str:
    """Normalize raw openFDA label text (strip stray tags/control chars/whitespace)."""
    if not text:
        return ""
    text = _HTML_TAG.sub(" ", text)
    text = _NON_PRINTABLE.sub(" ", text)
    return _MULTI_SPACE.sub(" ", text).strip()


def chunk_text(text: str, size: int = 180, overlap: int = 30) -> list[str]:
    """Split cleaned text into overlapping word windows.

    Why 180 words (~230-260 tokens)?
    `all-MiniLM-L6-v2` truncates inputs beyond 256 wordpiece tokens. Keeping
    chunks around 180 words with 30-word overlap keeps topics intact while
    preventing silent truncation at the tail of each chunk.
    """
    if size <= 0:
        raise ValueError("size must be positive")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must satisfy 0 <= overlap < size")

    cleaned = clean_text(text)
    words = cleaned.split()
    if not words:
        return []

    chunks: list[str] = []
    step = size - overlap
    for start in range(0, len(words), step):
        window = words[start : start + size]
        chunks.append(" ".join(window))
        if start + size >= len(words):
            break
    return chunks
