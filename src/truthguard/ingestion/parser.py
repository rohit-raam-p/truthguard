from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile


@dataclass(frozen=True)
class SourceUnit:
    text: str
    page_number: int | None
    paragraph_number: int | None
    source_file: str
    file_type: str


@dataclass(frozen=True)
class ParsedSource:
    source_file: str
    file_type: str
    units: tuple[SourceUnit, ...]


class SourceExtractionError(ValueError):
    """Raised when a supported file cannot provide usable text evidence."""


class UnsupportedFileTypeError(SourceExtractionError):
    """Raised when the source file type is not supported."""


class ParserDependencyError(SourceExtractionError):
    """Raised when a required file parser is unavailable."""


class EmptyDocumentError(SourceExtractionError):
    """Raised when extraction yields no text evidence."""


def parse_source(source_file: str | Path) -> ParsedSource:
    path = Path(source_file)
    if not path.is_file():
        raise FileNotFoundError(f"Source file does not exist: {path}")

    extension = path.suffix.casefold()
    if extension == ".pdf":
        return parse_pdf(path)
    if extension == ".docx":
        return parse_docx(path)
    raise UnsupportedFileTypeError(
        f"Unsupported file type {path.suffix or '<no extension>'!r}; expected PDF or DOCX"
    )


def parse_pdf(source_file: str | Path) -> ParsedSource:
    path = Path(source_file)
    try:
        from pypdf import PdfReader
        from pypdf.errors import PyPdfError
    except ImportError as error:
        raise ParserDependencyError("PDF extraction requires the pypdf package") from error

    try:
        reader = PdfReader(str(path))
        units = tuple(
            SourceUnit(
                text=text,
                page_number=page_number,
                paragraph_number=None,
                source_file=str(path),
                file_type="pdf",
            )
            for page_number, page in enumerate(reader.pages, start=1)
            if (text := page.extract_text()) and text.strip()
        )
    except (OSError, ValueError, PyPdfError) as error:
        raise SourceExtractionError(f"Could not extract text from PDF {path}: {error}") from error

    if not units:
        raise EmptyDocumentError(
            f"PDF {path} produced no extractable text; it may be empty or scanned/image-only"
        )
    return ParsedSource(str(path), "pdf", units)


def parse_docx(source_file: str | Path) -> ParsedSource:
    path = Path(source_file)
    try:
        from docx import Document
        from docx.opc.exceptions import PackageNotFoundError
    except ImportError as error:
        raise ParserDependencyError("DOCX extraction requires the python-docx package") from error

    try:
        document = Document(str(path))
        units = tuple(
            SourceUnit(
                text=paragraph.text,
                page_number=None,
                paragraph_number=paragraph_number,
                source_file=str(path),
                file_type="docx",
            )
            for paragraph_number, paragraph in enumerate(document.paragraphs, start=1)
            if paragraph.text and paragraph.text.strip()
        )
    except (OSError, BadZipFile, PackageNotFoundError, ValueError) as error:
        raise SourceExtractionError(f"Could not extract text from DOCX {path}: {error}") from error

    if not units:
        raise EmptyDocumentError(f"DOCX {path} produced no non-empty paragraphs")
    return ParsedSource(str(path), "docx", units)
