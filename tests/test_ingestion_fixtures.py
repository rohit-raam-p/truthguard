import re
from pathlib import Path

import pytest
from docx import Document
from pypdf import PdfWriter

from truthguard.ingestion import EmptyDocumentError, SourceExtractionError, ingest_document


FIXTURE_DIR = Path(__file__).parent / "fixtures" / "ingestion"
TRUSTED_SOURCE = "test-fixture-manifest"
EXPECTED_CLAIMS = (
    "Travel reimbursement limit: ₹5,000 per day.",
    "Employees must submit claims within 30 days.",
    "Manager approval is required for claims above ₹10,000.",
)


def trusted_metadata():
    return {
        "document_id": "TRAVEL-POLICY",
        "version": "1.0",
        "title": "Travel reimbursement policy",
        "status": "published",
        "owner": "Finance",
        "scope": "All employees",
        "effective_from": "2025-01-01",
        "effective_to": None,
        "supersedes": [],
        "metadata_source": TRUSTED_SOURCE,
        "metadata_verified": True,
    }


def normalize(text):
    return re.sub(r"\s+", " ", text).strip()


def assert_chunks_reconstruct_units(result):
    extracted = normalize(" ".join(unit.text for unit in result.parsed_source.units))
    chunk_text = normalize(" ".join(chunk.text for chunk in result.chunks))
    assert chunk_text == extracted


def test_real_pdf_fixture_extracts_two_pages_and_ingests_provenance():
    source_path = FIXTURE_DIR / "sample_policy.pdf"

    result = ingest_document(
        source_path,
        trusted_metadata(),
        trusted_metadata_sources=[TRUSTED_SOURCE],
        max_chunk_size=80,
    )

    assert result.parsed_source.file_type == "pdf"
    assert [unit.page_number for unit in result.parsed_source.units] == [1, 2]
    assert all(unit.paragraph_number is None for unit in result.parsed_source.units)
    extracted = "\n".join(unit.text for unit in result.parsed_source.units)
    for claim in EXPECTED_CLAIMS:
        assert claim in extracted
    assert "Travel Reimbursement Policy" in result.parsed_source.units[0].text
    assert "Claims and approvals" in result.parsed_source.units[1].text

    assert_chunks_reconstruct_units(result)
    assert {chunk.page_start for chunk in result.chunks} == {1, 2}
    assert all(chunk.page_start == chunk.page_end for chunk in result.chunks)
    assert all(chunk.paragraph_start is None and chunk.paragraph_end is None for chunk in result.chunks)
    assert all(chunk.source_file == str(source_path) for chunk in result.chunks)
    assert all(chunk.document_id == "TRAVEL-POLICY" for chunk in result.chunks)
    assert all(chunk.version == "1.0" for chunk in result.chunks)
    assert len({chunk.chunk_id for chunk in result.chunks}) == len(result.chunks)


def test_real_docx_fixture_extracts_paragraphs_and_ingests_provenance():
    source_path = FIXTURE_DIR / "sample_policy.docx"

    result = ingest_document(
        source_path,
        trusted_metadata(),
        trusted_metadata_sources=[TRUSTED_SOURCE],
        max_chunk_size=80,
    )

    assert result.parsed_source.file_type == "docx"
    assert [unit.paragraph_number for unit in result.parsed_source.units] == [1, 2, 3, 4, 5]
    assert all(unit.page_number is None for unit in result.parsed_source.units)
    extracted = "\n".join(unit.text for unit in result.parsed_source.units)
    for claim in EXPECTED_CLAIMS:
        assert claim in extracted
    assert result.parsed_source.units[0].text == "Travel Reimbursement Policy"
    assert result.parsed_source.units[2].text == "Claims and approvals"

    assert_chunks_reconstruct_units(result)
    assert {chunk.paragraph_start for chunk in result.chunks} == {1, 2, 3, 4, 5}
    assert all(chunk.paragraph_start == chunk.paragraph_end for chunk in result.chunks)
    assert all(chunk.page_start is None and chunk.page_end is None for chunk in result.chunks)
    assert all(chunk.source_file == str(source_path) for chunk in result.chunks)
    assert all(chunk.metadata_source == TRUSTED_SOURCE for chunk in result.chunks)
    assert all(chunk.metadata_verified is True for chunk in result.chunks)


def test_image_only_pdf_fixture_is_rejected_explicitly():
    with pytest.raises(EmptyDocumentError, match="scanned/image-only"):
        ingest_document(
            FIXTURE_DIR / "image_only_policy.pdf",
            trusted_metadata(),
            trusted_metadata_sources=[TRUSTED_SOURCE],
        )


def test_empty_pdf_document_is_rejected(tmp_path):
    source_path = tmp_path / "empty.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    with source_path.open("wb") as stream:
        writer.write(stream)

    with pytest.raises(EmptyDocumentError, match="no extractable text"):
        ingest_document(
            source_path,
            trusted_metadata(),
            trusted_metadata_sources=[TRUSTED_SOURCE],
        )


def test_empty_docx_document_is_rejected(tmp_path):
    source_path = tmp_path / "empty.docx"
    Document().save(source_path)

    with pytest.raises(EmptyDocumentError, match="no non-empty paragraphs"):
        ingest_document(
            source_path,
            trusted_metadata(),
            trusted_metadata_sources=[TRUSTED_SOURCE],
        )


@pytest.mark.parametrize("suffix", [".pdf", ".docx"])
def test_malformed_documents_raise_meaningful_extraction_error(tmp_path, suffix):
    source_path = tmp_path / f"malformed{suffix}"
    source_path.write_bytes(b"not a valid document")

    with pytest.raises(SourceExtractionError, match="Could not extract text"):
        ingest_document(
            source_path,
            trusted_metadata(),
            trusted_metadata_sources=[TRUSTED_SOURCE],
        )
