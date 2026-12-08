from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from .chunker import EvidenceChunk, chunk_source
from .metadata import DocumentMetadata, validate_metadata
from .parser import (
    EmptyDocumentError,
    ParsedSource,
    ParserDependencyError,
    SourceExtractionError,
    SourceUnit,
    UnsupportedFileTypeError,
    parse_docx,
    parse_pdf,
    parse_source,
)


@dataclass(frozen=True)
class IngestionResult:
    metadata: DocumentMetadata
    parsed_source: ParsedSource
    chunks: tuple[EvidenceChunk, ...]


def ingest_document(
    source_file: str | Path,
    structured_metadata: Mapping[str, Any],
    *,
    trusted_metadata_sources: Iterable[str],
    max_chunk_size: int = 1000,
) -> IngestionResult:
    metadata = validate_metadata(structured_metadata, trusted_metadata_sources)
    parsed_source = parse_source(source_file)
    chunks = chunk_source(parsed_source, metadata, max_chunk_size=max_chunk_size)
    return IngestionResult(metadata, parsed_source, tuple(chunks))


__all__ = [
    "DocumentMetadata",
    "EmptyDocumentError",
    "EvidenceChunk",
    "IngestionResult",
    "ParsedSource",
    "ParserDependencyError",
    "SourceExtractionError",
    "SourceUnit",
    "UnsupportedFileTypeError",
    "ingest_document",
    "parse_docx",
    "parse_pdf",
    "parse_source",
    "validate_metadata",
]