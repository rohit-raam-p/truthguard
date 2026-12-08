from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .metadata import DocumentMetadata
from .parser import ParsedSource, SourceUnit


@dataclass(frozen=True)
class EvidenceChunk:
    document_id: str
    version: str
    title: str
    status: str
    owner: str
    scope: str
    effective_from: str
    effective_to: str | None
    supersedes: tuple[str, ...]
    metadata_source: str
    metadata_verified: bool
    source_file: str
    file_type: str
    page_start: int | None
    page_end: int | None
    paragraph_start: int | None
    paragraph_end: int | None
    chunk_id: str
    text: str
    char_start: int
    char_end: int


def _text_spans(text: str, max_chunk_size: int) -> list[tuple[int, int]]:
    spans = []
    start = 0
    while start < len(text):
        end = min(start + max_chunk_size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start:
                end = boundary + 1
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if end > start:
            spans.append((start, end))
        start = max(end, start + 1)
        while start < len(text) and text[start].isspace():
            start += 1
    return spans


def _chunk_id(document_id: str, version: str, sequence: int) -> str:
    return f"{len(document_id)}:{document_id}:{len(version)}:{version}:{sequence:06d}"


def _build_chunk(
    metadata: DocumentMetadata,
    source: ParsedSource,
    unit: SourceUnit,
    text: str,
    char_start: int,
    char_end: int,
    sequence: int,
) -> EvidenceChunk:
    return EvidenceChunk(
        document_id=metadata.document_id,
        version=metadata.version,
        title=metadata.title,
        status=metadata.status,
        owner=metadata.owner,
        scope=metadata.scope,
        effective_from=metadata.effective_from.isoformat(),
        effective_to=metadata.effective_to.isoformat() if metadata.effective_to else None,
        supersedes=metadata.supersedes,
        metadata_source=metadata.metadata_source,
        metadata_verified=metadata.metadata_verified,
        source_file=unit.source_file or source.source_file,
        file_type=unit.file_type or source.file_type,
        page_start=unit.page_number,
        page_end=unit.page_number,
        paragraph_start=unit.paragraph_number,
        paragraph_end=unit.paragraph_number,
        chunk_id=_chunk_id(metadata.document_id, metadata.version, sequence),
        text=text,
        char_start=char_start,
        char_end=char_end,
    )


def chunk_source(
    parsed_source: ParsedSource,
    metadata: DocumentMetadata,
    max_chunk_size: int = 1000,
) -> list[EvidenceChunk]:
    _validate_metadata_source(metadata)
    if isinstance(max_chunk_size, bool) or not isinstance(max_chunk_size, int) or max_chunk_size < 1:
        raise ValueError("max_chunk_size must be a positive integer")
    if not parsed_source.units:
        raise ValueError("Parsed source contains no evidence units")

    chunks = []
    sequence = 1
    for unit in parsed_source.units:
        if not isinstance(unit.text, str) or not unit.text.strip():
            raise ValueError("Evidence source units must contain non-empty text")
        for char_start, char_end in _text_spans(unit.text, max_chunk_size):
            text = unit.text[char_start:char_end]
            if not text.strip():
                raise ValueError("Evidence chunks must contain non-empty text")
            chunks.append(
                _build_chunk(
                    metadata,
                    parsed_source,
                    unit,
                    text,
                    char_start,
                    char_end,
                    sequence,
                )
            )
            sequence += 1

    if not chunks:
        raise ValueError("Chunking produced no non-empty evidence")
    return chunks


def _validate_metadata_source(metadata: DocumentMetadata) -> None:
    if not metadata.metadata_verified or not metadata.metadata_source.strip():
        raise ValueError("Chunking requires validated, verified document metadata")


def chunk_units(
    units: Iterable[SourceUnit],
    source: ParsedSource,
    metadata: DocumentMetadata,
    max_chunk_size: int = 1000,
) -> list[EvidenceChunk]:
    _validate_metadata_source(metadata)
    parsed_source = ParsedSource(source.source_file, source.file_type, tuple(units))
    return chunk_source(parsed_source, metadata, max_chunk_size=max_chunk_size)
