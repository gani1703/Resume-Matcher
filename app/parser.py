"""Step 1: turn uploaded files into clean, anonymised text."""
import io
import re
from pathlib import Path

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE_RE = re.compile(
    r"(?:\+\d{1,3}[\s-]?)?\b\d{5}[\s-]?\d{5}\b"
    r"|(?:\+\d{1,3}[\s-]?)?\b\d{3}[\s-]\d{3}[\s-]\d{4}\b"
)


def extract_text(file_bytes: bytes, filename: str) -> str:
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return _read_pdf(file_bytes)
    if ext == ".docx":
        return _read_docx(file_bytes)
    if ext == ".txt":
        return file_bytes.decode("utf-8", errors="ignore")
    raise ValueError(f"Unsupported file type: {ext}")


def _read_pdf(file_bytes: bytes) -> str:
    import fitz  # PyMuPDF

    with fitz.open(stream=file_bytes, filetype="pdf") as doc:
        return "\n".join(page.get_text() for page in doc)


def _read_docx(file_bytes: bytes) -> str:
    from docx import Document

    doc = Document(io.BytesIO(file_bytes))
    parts = [p.text for p in doc.paragraphs]
    for table in doc.tables:
        for row in table.rows:
            parts.extend(cell.text for cell in row.cells)
    return "\n".join(parts)


def clean_text(text: str, anonymise: bool = True) -> str:
    """Normalise whitespace and mask contact details (a simple bias-reduction step)."""
    text = text.replace("\r", "\n")
    if anonymise:
        text = EMAIL_RE.sub("[email]", text)
        text = PHONE_RE.sub("[phone]", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
