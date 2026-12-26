"""Extract clean plain-text corpus from a PDF file using pypdf.

Designed for browser-printed text corpora (such as Tiny Shakespeare saved as PDF):
strips timestamps, URL headers/footers, and page numbers, normalizes line endings
and whitespace, and writes UTF-8 text to ``data/input.txt``.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List, Tuple

from pypdf import PdfReader

# Patterns commonly injected by browser "Print to PDF" or PDF page headers/footers.
ARTIFACT_PATTERNS: Tuple[re.Pattern[str], ...] = (
    # Browser print timestamp, e.g. "12/25/26, 4:34 PM" or "12/25/2026, 4:34 PM ..."
    re.compile(r"^\d{1,2}/\d{1,2}/\d{2,4},\s+\d{1,2}:\d{2}\s*(?:AM|PM)(?:\s+.*)?$", re.IGNORECASE),
    # Raw GitHub / web URLs on header/footer lines
    re.compile(r"^(?:https?://)?raw\.githubusercontent\.com/\S+(?:\s+\d+/\d+)?$", re.IGNORECASE),
    re.compile(r"^https?://\S+(?:\s+\d+/\d+)?$", re.IGNORECASE),
    # Page counters like "1/580", "Page 1 of 580", "- 12 -"
    re.compile(r"^\d+\s*/\s*\d+$"),
    re.compile(r"^page\s+\d+(?:\s+of\s+\d+)?$", re.IGNORECASE),
    re.compile(r"^[-–—]\s*\d+\s*[-–—]$"),
)

# Speaker header heuristic (e.g. "First Citizen:", "MENENIUS:", "KING RICHARD III:")
SPEAKER_HEADER_RE = re.compile(r"^[A-Za-z0-9 .'\-]{1,40}:$")


def is_artifact_line(line: str) -> bool:
    """Return True if a stripped line matches a known PDF print header/footer."""
    s = line.strip()
    if not s:
        return False
    return any(pat.match(s) for pat in ARTIFACT_PATTERNS)


def clean_extracted_text(pages_text: List[str], restore_speaker_breaks: bool = True) -> Tuple[str, Dict[str, int]]:
    """Strip print headers/footers, normalize whitespace, and optionally restore blank lines before speakers."""
    cleaned_lines: List[str] = []
    stripped_artifacts = 0

    for page_text in pages_text:
        normalized = page_text.replace("\r\n", "\n").replace("\r", "\n")
        for raw_line in normalized.split("\n"):
            # Normalize trailing whitespace and tabs/non-breaking spaces
            line = raw_line.replace("\u00a0", " ").rstrip()
            if is_artifact_line(line):
                stripped_artifacts += 1
                continue
            if not line.strip():
                # Collapse consecutive blank lines
                if cleaned_lines and cleaned_lines[-1] != "":
                    cleaned_lines.append("")
                continue
            if (
                restore_speaker_breaks
                and cleaned_lines
                and cleaned_lines[-1] != ""
                and SPEAKER_HEADER_RE.match(line.strip())
            ):
                cleaned_lines.append("")
            cleaned_lines.append(line)

    # Trim leading/trailing blank lines
    while cleaned_lines and cleaned_lines[0] == "":
        cleaned_lines.pop(0)
    while cleaned_lines and cleaned_lines[-1] == "":
        cleaned_lines.pop()

    text = "\n".join(cleaned_lines) + "\n"
    stats = {
        "pages": len(pages_text),
        "artifact_lines_stripped": stripped_artifacts,
        "output_lines": len(cleaned_lines),
        "output_chars": len(text),
    }
    return text, stats


def ingest_pdf(
    pdf_path: Path,
    output_path: Path,
    restore_speaker_breaks: bool = True,
) -> Dict[str, int]:
    """Read ``pdf_path`` with pypdf, clean extracted text, and write ``output_path``."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    reader = PdfReader(str(pdf_path))
    pages_text = [(page.extract_text() or "") for page in reader.pages]
    cleaned, stats = clean_extracted_text(
        pages_text,
        restore_speaker_breaks=restore_speaker_breaks,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(cleaned, encoding="utf-8", newline="\n")
    return stats


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Extract clean text from a PDF into data/input.txt.")
    parser.add_argument(
        "--pdf",
        type=Path,
        default=repo_root / "tinyshakespeare_input.pdf",
        help="Path to the source PDF file (default: ./tinyshakespeare_input.pdf).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=repo_root / "data" / "input.txt",
        help="Destination plain-text file (default: ./data/input.txt).",
    )
    parser.add_argument(
        "--no-speaker-breaks",
        action="store_true",
        help="Do not insert blank lines before detected SPEAKER: headers.",
    )
    args = parser.parse_args()

    stats = ingest_pdf(
        pdf_path=args.pdf,
        output_path=args.output,
        restore_speaker_breaks=not args.no_speaker_breaks,
    )
    print(f"Ingested PDF: {args.pdf}")
    print(f"Wrote clean corpus: {args.output}")
    print(f"Pages processed:         {stats['pages']:,}")
    print(f"Artifact lines stripped: {stats['artifact_lines_stripped']:,}")
    print(f"Output lines:            {stats['output_lines']:,}")
    print(f"Output characters:       {stats['output_chars']:,}")


if __name__ == "__main__":
    main()
