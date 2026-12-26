"""Document text extraction and sliding-window chunking implemented from scratch."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from typing import List


@dataclass
class TextChunk:
    chunk_id: str
    doc_id: str
    source: str
    chunk_index: int
    start_char: int
    end_char: int
    text: str


def extract_text_from_bytes(filename: str, raw_bytes: bytes) -> str:
    """Extract clean UTF-8 text from PDF or plain-text/code/markdown files."""
    lower = filename.lower()
    if lower.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(raw_bytes))
        pages: List[str] = []
        for idx, page in enumerate(reader.pages):
            txt = (page.extract_text() or "").strip()
            if txt:
                pages.append(f"[Page {idx + 1}]\n{txt}")
        return "\n\n".join(pages)

    # Plain text / markdown / source code
    return raw_bytes.decode("utf-8", errors="replace")


def _normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _find_split_point(text: str, start: int, target_end: int) -> int:
    """Prefer splitting on paragraph, newline, sentence, or space near target_end."""
    if target_end >= len(text):
        return len(text)

    window_start = max(start + int((target_end - start) * 0.55), start + 1)
    window = text[window_start:target_end]

    for sep in ("\n\n", "\n", ". ", "? ", "! ", "; ", " "):
        pos = window.rfind(sep)
        if pos != -1:
            return window_start + pos + len(sep)
    return target_end


def chunk_text(
    text: str,
    doc_id: str,
    source: str,
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> List[TextChunk]:
    """Split text into overlapping chunks without external RAG frameworks."""
    cleaned = _normalize_whitespace(text)
    if not cleaned:
        return []

    chunk_size = max(100, int(chunk_size))
    chunk_overlap = max(0, min(int(chunk_overlap), chunk_size // 2))

    chunks: List[TextChunk] = []
    n = len(cleaned)
    start = 0
    idx = 0

    while start < n:
        target_end = min(start + chunk_size, n)
        end = _find_split_point(cleaned, start, target_end)
        if end <= start:
            end = target_end

        segment = cleaned[start:end].strip()
        if segment:
            chunks.append(
                TextChunk(
                    chunk_id=f"{doc_id}::chunk-{idx}",
                    doc_id=doc_id,
                    source=source,
                    chunk_index=idx,
                    start_char=start,
                    end_char=end,
                    text=segment,
                )
            )
            idx += 1

        if end >= n:
            break
        next_start = max(end - chunk_overlap, start + 1)
        start = next_start

    return chunks
