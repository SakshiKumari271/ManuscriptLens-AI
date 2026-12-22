"""Document loading, text cleaning, and metadata normalization for RAG.

Supports:
- TXT files (UTF-8 / UTF-8-SIG / Latin-1 fallback)
- PDF files (page-by-page extraction via pdfplumber with PyPDF2 fallback)
- OCR / manual / sample manuscript text wrapped with document & page metadata
"""

from __future__ import annotations

import io
import logging
import re
import unicodedata
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class DocumentPage:
    """Single page or folio of extracted text with provenance metadata."""

    document_name: str
    page_number: int
    text: str
    source_type: str = "text"  # "ocr" | "txt" | "pdf" | "sample" | "manual"


@dataclass
class LoadedDocument:
    """Container representing one manuscript or uploaded document."""

    document_name: str
    source_type: str
    pages: List[DocumentPage] = field(default_factory=list)
    warning: Optional[str] = None

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def total_chars(self) -> int:
        return sum(len(p.text) for p in self.pages)

    @property
    def full_text(self) -> str:
        return "\n\n".join(p.text for p in self.pages if p.text.strip()).strip()


def clean_manuscript_text(text: str) -> str:
    """Normalize Unicode (NFC) and whitespace while preserving Devanagari script."""
    if not text:
        return ""
    normalized = unicodedata.normalize("NFC", text)
    # Normalize CRLF/CR to LF and remove null/control characters (keep \n and \t).
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = "".join(
        ch for ch in normalized if ch in ("\n", "\t") or unicodedata.category(ch)[0] != "C"
    )
    # Collapse horizontal runs of spaces/tabs on each line without dropping line breaks.
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in normalized.split("\n")]
    cleaned = "\n".join(lines)
    # Limit excessive blank lines to at most one blank line between paragraphs.
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def document_from_text(
    document_name: str,
    text: str,
    source_type: str = "ocr",
    page_number: int = 1,
) -> LoadedDocument:
    """Wrap raw text (e.g., OCR output or sample text) into a ``LoadedDocument``."""
    cleaned = clean_manuscript_text(text)
    name = (document_name or "Untitled Manuscript").strip()
    pages = (
        [DocumentPage(document_name=name, page_number=max(1, int(page_number)), text=cleaned, source_type=source_type)]
        if cleaned
        else []
    )
    return LoadedDocument(document_name=name, source_type=source_type, pages=pages)


def load_txt_document(filename: str, data: bytes) -> LoadedDocument:
    """Load a plain-text file preserving UTF-8 Devanagari characters."""
    if not data:
        raise ValueError(f"Uploaded TXT file '{filename}' is empty.")

    decoded: Optional[str] = None
    for encoding in ("utf-8-sig", "utf-8", "utf-16", "latin-1"):
        try:
            decoded = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if decoded is None:
        raise ValueError(f"Could not decode '{filename}' as text.")

    cleaned = clean_manuscript_text(decoded)
    if not cleaned:
        raise ValueError(f"Uploaded TXT file '{filename}' contains no readable text.")

    return LoadedDocument(
        document_name=filename,
        source_type="txt",
        pages=[DocumentPage(document_name=filename, page_number=1, text=cleaned, source_type="txt")],
    )


def _extract_pdf_with_pdfplumber(data: bytes) -> List[Tuple[int, str]]:
    import pdfplumber

    extracted: List[Tuple[int, str]] = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for idx, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            extracted.append((idx, text))
    return extracted


def _extract_pdf_with_pypdf2(data: bytes) -> List[Tuple[int, str]]:
    from PyPDF2 import PdfReader

    reader = PdfReader(io.BytesIO(data))
    extracted: List[Tuple[int, str]] = []
    for idx, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        extracted.append((idx, text))
    return extracted


def load_pdf_document(filename: str, data: bytes) -> LoadedDocument:
    """Extract text page-by-page from a PDF, preserving exact 1-based page numbers."""
    if not data:
        raise ValueError(f"Uploaded PDF file '{filename}' is empty.")

    raw_pages: Optional[List[Tuple[int, str]]] = None
    errors: List[str] = []

    for label, extractor in (
        ("pdfplumber", _extract_pdf_with_pdfplumber),
        ("PyPDF2", _extract_pdf_with_pypdf2),
    ):
        try:
            raw_pages = extractor(data)
            break
        except ImportError:
            errors.append(f"{label} not installed")
        except Exception as exc:  # noqa: BLE001
            logger.warning("PDF extraction with %s failed for %s: %s", label, filename, exc)
            errors.append(f"{label}: {exc}")

    if raw_pages is None:
        raise RuntimeError(
            f"Unable to read PDF '{filename}'. Details: " + "; ".join(errors)
        )

    pages: List[DocumentPage] = []
    empty_pages = 0
    for page_num, text in raw_pages:
        cleaned = clean_manuscript_text(text)
        if cleaned:
            pages.append(
                DocumentPage(
                    document_name=filename,
                    page_number=page_num,
                    text=cleaned,
                    source_type="pdf",
                )
            )
        else:
            empty_pages += 1

    warning: Optional[str] = None
    if not pages:
        warning = (
            f"No selectable text was found in '{filename}' ({len(raw_pages)} page(s)). "
            "It may be a scanned/image-only PDF; export pages as JPG/PNG to process via OCR."
        )
    elif empty_pages > 0:
        warning = (
            f"{empty_pages} of {len(raw_pages)} page(s) in '{filename}' contained no extractable text "
            "and were skipped."
        )

    return LoadedDocument(
        document_name=filename,
        source_type="pdf",
        pages=pages,
        warning=warning,
    )
