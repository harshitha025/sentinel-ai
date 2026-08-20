from pathlib import Path

import pymupdf
from docx import Document as DocxDocument


def extract_text(file_path: str, content_type: str) -> str:
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if content_type == "application/pdf":
        return _extract_pdf_text(path)

    if content_type == "text/plain":
        return path.read_text(encoding="utf-8", errors="ignore")

    if (
        content_type
        == "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    ):
        return _extract_docx_text(path)

    raise ValueError(f"Unsupported content type: {content_type}")


def _extract_pdf_text(path: Path) -> str:
    text_parts = []

    with pymupdf.open(path) as pdf:
        for page in pdf:
            page_text = page.get_text("text").strip()

            if page_text:
                text_parts.append(page_text)

    return "\n\n".join(text_parts)


def _extract_docx_text(path: Path) -> str:
    document = DocxDocument(path)

    paragraphs = [
        paragraph.text.strip()
        for paragraph in document.paragraphs
        if paragraph.text.strip()
    ]

    return "\n\n".join(paragraphs)