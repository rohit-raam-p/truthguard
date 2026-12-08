from dataclasses import replace
from datetime import date

import pytest

from truthguard.evidence.adapter import adapt_retrieved_chunks
from truthguard.ingestion.chunker import chunk_source
from truthguard.ingestion.metadata import DocumentMetadata
from truthguard.ingestion.parser import ParsedSource, SourceUnit


TRUSTED_SOURCE = "manifest://hr-policy-registry"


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
        "metadata_source": TRUSTED_SOURCE,
        "metadata_verified": True,
    }
    values.update(updates)
    return DocumentMetadata(**values)


def make_chunk(text, *, metadata_updates=None, **chunk_updates):
    document_metadata = metadata(**(metadata_updates or {}))
    source = ParsedSource(
        "policy.pdf",
        "pdf",
        (SourceUnit(text, 1, None, "policy.pdf", "pdf"),),
    )
    chunking_metadata = (
        document_metadata
        if document_metadata.metadata_verified
        else replace(document_metadata, metadata_verified=True)
    )
    chunk = chunk_source(source, chunking_metadata)[0]
    if not document_metadata.metadata_verified:
        chunk = replace(chunk, metadata_verified=False)
    return replace(chunk, **chunk_updates)


def test_groups_multiple_chunks_from_one_document_version_in_source_order():
    second = make_chunk("Second evidence.", chunk_id="chunk-2", char_start=20)
    first = make_chunk("First evidence.", chunk_id="chunk-1", char_start=0)

    adapted = adapt_retrieved_chunks([second, first], [TRUSTED_SOURCE])

    assert len(adapted.groups) == 1
    group = adapted.groups[0]
    assert (group.document_id, group.version) == ("HR-001", "1.0")
    assert [chunk.text for chunk in group.chunks] == [
        "First evidence.",
        "Second evidence.",
    ]
    assert group.aggregated_text == "First evidence.\nSecond evidence."
    assert group.authority_eligible is True
    assert group.to_precedence_document()["text"] == group.aggregated_text


def test_groups_versions_and_distinct_documents_separately():
    chunks = [
        make_chunk("Document A version 2.", metadata_updates={"version": "2.0"}),
        make_chunk("Document B.", metadata_updates={"document_id": "HR-002"}),
        make_chunk("Document A version 1."),
    ]

    adapted = adapt_retrieved_chunks(chunks, [TRUSTED_SOURCE])

    assert [(group.document_id, group.version) for group in adapted.groups] == [
        ("HR-001", "1.0"),
        ("HR-001", "2.0"),
        ("HR-002", "1.0"),
    ]


@pytest.mark.parametrize(
    ("field", "value"),
    [("document_id", ""), ("version", " ")],
)
def test_missing_identity_remains_ungrouped(field, value):
    chunk = make_chunk("Evidence.", **{field: value})

    adapted = adapt_retrieved_chunks([chunk], [TRUSTED_SOURCE])

    assert adapted.groups == ()
    assert adapted.ungrouped_chunks == (chunk,)
    assert adapted.precedence_documents == ()
    assert adapted.validation_warnings


def test_noncanonical_identity_is_not_normalized_into_authority():
    chunk = make_chunk("Evidence.", document_id=" HR-001 ")

    adapted = adapt_retrieved_chunks([chunk], [TRUSTED_SOURCE])

    assert (adapted.groups[0].document_id, adapted.groups[0].version) == (
        " HR-001 ",
        "1.0",
    )
    assert adapted.groups[0].authority_eligible is False
    assert adapted.precedence_documents == ()


def test_duplicate_chunk_ids_with_identical_content_are_deduplicated():
    chunk = make_chunk("Repeated evidence.", chunk_id="duplicate")
    duplicate = replace(chunk)

    adapted = adapt_retrieved_chunks([chunk, duplicate], [TRUSTED_SOURCE])

    group = adapted.groups[0]
    assert len(group.chunks) == 1
    assert group.original_chunks == (chunk, duplicate)
    assert group.aggregated_text == "Repeated evidence."
    assert any("deduplicated" in warning for warning in group.validation_warnings)


def test_duplicate_chunk_ids_with_conflicting_content_are_flagged_and_retained():
    first = make_chunk("First content.", chunk_id="duplicate")
    second = replace(first, text="Different content.")

    adapted = adapt_retrieved_chunks([first, second], [TRUSTED_SOURCE])

    group = adapted.groups[0]
    assert group.conflicting_chunk_ids == ("duplicate",)
    assert {chunk.text for chunk in group.chunks} == {
        "First content.",
        "Different content.",
    }
    assert group.authority_eligible is False
    assert not adapted.precedence_documents


def test_inconsistent_metadata_is_exposed_without_selecting_a_value():
    first = make_chunk("First evidence.")
    second = make_chunk(
        "Second evidence.",
        metadata_updates={"title": "Different policy title"},
        chunk_id="second",
    )

    group = adapt_retrieved_chunks([first, second], [TRUSTED_SOURCE]).groups[0]

    assert group.metadata_consistent is False
    assert group.metadata is None
    assert group.metadata_values["title"] == (
        "Different policy title",
        "Travel policy",
    )
    assert group.authority_eligible is False
    assert any("No single metadata value was selected" in warning for warning in group.validation_warnings)


@pytest.mark.parametrize(
    ("metadata_updates", "trusted_sources", "expected_eligible"),
    [
        ({}, [TRUSTED_SOURCE], True),
        ({}, ["manifest://other"], False),
        ({"metadata_verified": False}, [TRUSTED_SOURCE], False),
    ],
)
def test_authority_requires_trusted_verified_metadata(
    metadata_updates, trusted_sources, expected_eligible
):
    chunk = make_chunk("Evidence.", metadata_updates=metadata_updates)

    group = adapt_retrieved_chunks([chunk], trusted_sources).groups[0]

    assert group.metadata["metadata_source"] == TRUSTED_SOURCE
    assert group.metadata["metadata_verified"] is metadata_updates.get(
        "metadata_verified", True
    )
    assert group.authority_eligible is expected_eligible
    assert bool(adapt_retrieved_chunks([chunk], trusted_sources).precedence_documents) is expected_eligible
    if not expected_eligible:
        with pytest.raises(ValueError, match="not eligible"):
            group.to_precedence_document()


def test_preserves_original_chunk_references_and_source_locations():
    page_one = make_chunk("Page one.", chunk_id="one", page_start=1, page_end=1)
    page_two = make_chunk("Page two.", chunk_id="two", page_start=2, page_end=2)

    group = adapt_retrieved_chunks([page_two, page_one], [TRUSTED_SOURCE]).groups[0]

    assert group.original_chunks == (page_one, page_two)
    assert [(chunk.page_start, chunk.page_end) for chunk in group.chunks] == [
        (1, 1),
        (2, 2),
    ]


def test_duplicate_chunk_canonical_reference_is_deterministic():
    later = make_chunk(
        "Same evidence.",
        chunk_id="duplicate",
        page_start=2,
        page_end=2,
    )
    earlier = replace(later, page_start=1, page_end=1)

    first = adapt_retrieved_chunks([later, earlier], [TRUSTED_SOURCE]).groups[0]
    second = adapt_retrieved_chunks([earlier, later], [TRUSTED_SOURCE]).groups[0]

    assert first.chunks == second.chunks
    assert first.chunks[0].page_start == 1
    assert {chunk.page_start for chunk in first.original_chunks} == {1, 2}


def test_group_and_chunk_order_is_deterministic():
    chunks = [
        make_chunk("B.", metadata_updates={"document_id": "B"}, chunk_id="b"),
        make_chunk("Version two.", metadata_updates={"version": "2.0"}, chunk_id="v2"),
        make_chunk("A.", metadata_updates={"document_id": "A"}, chunk_id="a"),
    ]

    first = adapt_retrieved_chunks(chunks, [TRUSTED_SOURCE])
    second = adapt_retrieved_chunks(reversed(chunks), [TRUSTED_SOURCE])

    assert [
        (group.document_id, group.version, group.aggregated_text)
        for group in first.groups
    ] == [
        (group.document_id, group.version, group.aggregated_text)
        for group in second.groups
    ]


def test_empty_input_returns_empty_adapted_evidence():
    adapted = adapt_retrieved_chunks([], [TRUSTED_SOURCE])

    assert adapted.groups == ()
    assert adapted.ungrouped_chunks == ()
    assert adapted.verification_chunks == ()
    assert adapted.precedence_documents == ()
    assert adapted.validation_warnings == ()
