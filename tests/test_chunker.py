from dataclasses import replace
from datetime import date

import pytest

from truthguard.ingestion.chunker import chunk_source
from truthguard.ingestion.metadata import DocumentMetadata
from truthguard.ingestion.parser import ParsedSource, SourceUnit


def metadata(**updates):
    values = {
        "document_id": "HR-001",
        "version": "1.0",
        "title": "Travel policy",
        "status": "approved",
        "owner": "Human Resources",
        "scope": "All full-time employees",
        "effective_from": date(2025, 1, 1),
        "effective_to": None,
        "supersedes": ("HR-000",),
        "metadata_source": "manifest://hr-policy-registry",
        "metadata_verified": True,
    }
    values.update(updates)
    return DocumentMetadata(**values)


def unit(text, *, page=None, paragraph=None, source_file="policy.pdf", file_type="pdf"):
    return SourceUnit(
        text=text,
        page_number=page,
        paragraph_number=paragraph,
        source_file=source_file,
        file_type=file_type,
    )


def parsed(*units):
    return ParsedSource("policy.pdf", "pdf", tuple(units))


def test_chunk_ids_are_stable_for_same_metadata_and_source():
    source = parsed(unit("First policy evidence.", page=1))

    first = chunk_source(source, metadata())
    second = chunk_source(source, metadata())

    assert [chunk.chunk_id for chunk in first] == [chunk.chunk_id for chunk in second]


def test_different_versions_have_distinct_chunk_ids():
    source = parsed(unit("Policy evidence.", page=1))

    first = chunk_source(source, metadata(version="1.0"))
    second = chunk_source(source, metadata(version="2.0"))

    assert first[0].chunk_id != second[0].chunk_id


def test_preserves_page_and_paragraph_provenance_and_source_order():
    source = ParsedSource(
        "policy.docx",
        "docx",
        (
            unit("First paragraph evidence.", paragraph=1, source_file="policy.docx", file_type="docx"),
            unit("Second paragraph evidence.", paragraph=3, source_file="policy.docx", file_type="docx"),
        ),
    )

    chunks = chunk_source(source, metadata())

    assert [chunk.text for chunk in chunks] == [
        "First paragraph evidence.",
        "Second paragraph evidence.",
    ]
    assert [(chunk.paragraph_start, chunk.paragraph_end) for chunk in chunks] == [
        (1, 1),
        (3, 3),
    ]
    assert all(chunk.page_start is None and chunk.page_end is None for chunk in chunks)


def test_splits_source_unit_with_original_location_and_character_offsets():
    text = "Alpha evidence. Bravo evidence. Charlie evidence."
    source = parsed(unit(text, page=4))

    chunks = chunk_source(source, metadata(), max_chunk_size=20)

    assert len(chunks) > 1
    assert all(chunk.page_start == chunk.page_end == 4 for chunk in chunks)
    assert all(len(chunk.text) <= 20 for chunk in chunks)
    assert all(
        text[chunk.char_start:chunk.char_end] == chunk.text
        for chunk in chunks
    )
    assert chunks[0].char_start == 0
    assert chunks[-1].char_end == len(text.rstrip())


def test_chunks_preserve_all_document_level_metadata():
    chunk = chunk_source(parsed(unit("Evidence.", page=2)), metadata())[0]

    assert chunk.document_id == "HR-001"
    assert chunk.version == "1.0"
    assert chunk.title == "Travel policy"
    assert chunk.status == "approved"
    assert chunk.owner == "Human Resources"
    assert chunk.scope == "All full-time employees"
    assert chunk.effective_from == "2025-01-01"
    assert chunk.effective_to is None
    assert chunk.supersedes == ("HR-000",)
    assert chunk.metadata_source == "manifest://hr-policy-registry"
    assert chunk.metadata_verified is True
    assert chunk.source_file == "policy.pdf"
    assert chunk.file_type == "pdf"
    assert chunk.text == "Evidence."


@pytest.mark.parametrize("text", ["", "   "])
def test_empty_evidence_units_are_rejected(text):
    with pytest.raises(ValueError, match="non-empty"):
        chunk_source(parsed(unit(text, page=1)), metadata())


def test_empty_parsed_source_is_rejected():
    with pytest.raises(ValueError, match="no evidence"):
        chunk_source(parsed(), metadata())


@pytest.mark.parametrize("size", [0, -1, True, 1.5])
def test_invalid_chunk_size_is_rejected(size):
    with pytest.raises(ValueError, match="positive integer"):
        chunk_source(parsed(unit("Evidence.", page=1)), metadata(), max_chunk_size=size)


def test_unverified_metadata_cannot_be_chunked_for_authority_use():
    unverified = replace(metadata(), metadata_verified=False)

    with pytest.raises(ValueError, match="verified"):
        chunk_source(parsed(unit("Evidence.", page=1)), unverified)
