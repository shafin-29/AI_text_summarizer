"""File readers, counters and small helpers."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import List

BASE_DIR = Path(__file__).parent
SAMPLES_DIR = BASE_DIR / "samples"


class FileReadError(Exception):
    """Raised when an uploaded file cannot be read."""


def count_words(text: str) -> int:
    """Return the number of whitespace-separated words."""
    return len(text.split())


def count_chars(text: str) -> int:
    """Return the number of characters."""
    return len(text)


def read_txt(data: bytes) -> str:
    """Decode a text file, trying UTF-8 then Latin-1."""
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("latin-1", errors="replace")


def read_pdf(data: bytes) -> str:
    """Extract text from a PDF (text-based PDFs only; scans need OCR)."""
    from pypdf import PdfReader  # lazy import

    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted:
            raise FileReadError("This PDF is password-protected.")
        pages = [(page.extract_text() or "") for page in reader.pages]
    except FileReadError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise FileReadError(f"Could not read the PDF: {exc}") from exc
    text = "\n\n".join(p.strip() for p in pages if p.strip())
    if not text:
        raise FileReadError("No text found in the PDF (it may be a scanned image).")
    return text


def read_docx(data: bytes) -> str:
    """Extract paragraph text from a .docx file."""
    from docx import Document  # lazy import

    try:
        doc = Document(BytesIO(data))
    except Exception as exc:  # noqa: BLE001
        raise FileReadError(f"Could not read the Word file: {exc}") from exc
    text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    if not text:
        raise FileReadError("No text found in the Word document.")
    return text


def read_uploaded_file(name: str, data: bytes) -> str:
    """Dispatch to the right reader based on file extension."""
    ext = Path(name).suffix.lower()
    readers = {".txt": read_txt, ".pdf": read_pdf, ".docx": read_docx}
    if ext not in readers:
        raise FileReadError(f"Unsupported file type: {ext or 'unknown'}")
    return readers[ext](data).strip()


def list_samples() -> List[str]:
    """Return display names of the sample articles."""
    return [p.stem.replace("_", " ").title() for p in sorted(SAMPLES_DIR.glob("*.txt"))]


def load_sample(display_name: str) -> str:
    """Load a sample article by display name."""
    path = SAMPLES_DIR / (display_name.lower().replace(" ", "_") + ".txt")
    return path.read_text(encoding="utf-8")


def load_css(path: Path | None = None) -> str:
    """Read the stylesheet."""
    return (path or BASE_DIR / "styles.css").read_text(encoding="utf-8")


def to_markdown(summary: str, meta: dict) -> str:
    """Format a summary as a markdown document with a metadata header."""
    return (
        f"# Summary ({meta.get('length', '')})\n\n"
        f"*Model: {meta.get('model', '')} | Original words: {meta.get('original_words', '')} | "
        f"Summary words: {meta.get('summary_words', '')}*\n\n{summary}\n"
    )
