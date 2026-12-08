from dataclasses import replace
from datetime import date

import pytest

from truthguard import pipeline
from truthguard.demo_data import DEMO_DOCUMENTS, DEMO_QUESTIONS
from truthguard.ingestion.chunker import chunk_source
from truthguard.ingestion.metadata import DocumentMetadata
from truthguard.ingestion.parser import ParsedSource, SourceUnit
from truthguard.verification import conflict


TRUSTED_SOURCE = "manifest://policy-registry"


def make_chunks(
    document_id="POL-1",
    version="1.0",
    *texts,
    title="Travel reimbursement policy",
    status="approved",
    supersedes=(),
    metadata_source=TRUSTED_SOURCE,
    metadata_verified=True,
    scope="All full-time employees",
    effective_from=date(2025, 1, 1),
):
    metadata = DocumentMetadata(
        document_id=document_id,
        version=version,
        title=title,
        status=status,
        owner="Human Resources",
        scope=scope,
        effective_from=effective_from,
        effective_to=None,
        supersedes=tuple(supersedes),
        metadata_source=metadata_source,
        metadata_verified=metadata_verified,
    )
    units = tuple(
        SourceUnit(
            text=text,
            page_number=index,
            paragraph_number=None,
            source_file=f"{document_id}.pdf",
            file_type="pdf",
        )
        for index, text in enumerate(texts, start=1)
    )
    parsed = ParsedSource(f"{document_id}.pdf", "pdf", units)
    chunking_metadata = (
        metadata
        if metadata_verified
        else replace(metadata, metadata_verified=True)
    )
    chunks = chunk_source(parsed, chunking_metadata)
    if not metadata_verified:
        chunks = [replace(chunk, metadata_verified=False) for chunk in chunks]
    return chunks


def use_identity_retrieval(monkeypatch):
    monkeypatch.setattr(
        pipeline,
        "retrieve",
        lambda question, documents, top_k=5: (list(documents), "test retrieval"),
    )


def use_label(monkeypatch, label):
    monkeypatch.setattr(
        conflict,
        "classify_pairs",
        lambda pairs, model_id=None: [
            {"predicted_label": label} for _ in pairs
        ],
    )


def test_multiple_chunks_from_one_version_are_not_compared_as_documents(monkeypatch):
    chunks = make_chunks(
        "POL-1",
        "1.0",
        "The daily travel reimbursement limit is $50.",
        "The daily travel reimbursement limit applies to approved business travel.",
    )
    use_identity_retrieval(monkeypatch)
    monkeypatch.setattr(
        conflict,
        "classify_pairs",
        lambda *args, **kwargs: pytest.fail("Same-version chunks must not be compared"),
    )

    result = pipeline.answer_question(
        "daily travel reimbursement limit",
        chunks,
        trusted_metadata_sources=[TRUSTED_SOURCE],
    )

    assert result["status"] == "RESOLVED"
    assert result["nli_status"] == "no_relevant_pairs"
    assert len(result["document_versions"]) == 1
    assert len(result["document_versions"][0].chunks) == 2
    assert len(result["citations"]) == 2


def test_conflicting_versions_retain_chunk_provenance_and_require_review(monkeypatch):
    chunks = [
        *make_chunks("POL-1", "1.0", "The daily travel reimbursement limit is $50."),
        *make_chunks("POL-2", "2.0", "The daily travel reimbursement limit is $75."),
    ]
    use_identity_retrieval(monkeypatch)
    use_label(monkeypatch, "contradiction")

    result = pipeline.answer_question(
        "daily travel reimbursement limit",
        chunks,
        trusted_metadata_sources=[TRUSTED_SOURCE],
    )

    assert result["conflict_detected"] is True
    assert result["status"] == "HUMAN_REVIEW_REQUIRED"
    assert result["nli_results"]
    comparison = result["nli_results"][0]
    assert comparison["premise_chunk_id"] in {chunk.chunk_id for chunk in chunks}
    assert comparison["hypothesis_chunk_id"] in {chunk.chunk_id for chunk in chunks}
    assert comparison["premise_source_file"]
    assert comparison["premise_page_start"] is not None


def test_verified_supersession_resolves_conflicting_document_versions(monkeypatch):
    chunks = [
        *make_chunks("POL-1", "1.0", "The daily travel reimbursement limit is $50."),
        *make_chunks(
            "POL-2",
            "2.0",
            "The daily travel reimbursement limit is $75.",
            supersedes=("POL-1",),
            effective_from=date(2026, 1, 1),
        ),
    ]
    use_identity_retrieval(monkeypatch)
    use_label(monkeypatch, "contradiction")

    result = pipeline.answer_question(
        "daily travel reimbursement limit",
        chunks,
        trusted_metadata_sources=[TRUSTED_SOURCE],
    )

    assert result["status"] == "RESOLVED"
    assert result["governing_document"] == "POL-2"
    assert result["conflict_detected"] is True


def test_same_document_id_versions_are_not_mistaken_for_one_precedence_winner(
    monkeypatch,
):
    chunks = [
        *make_chunks("POL-1", "1.0", "Remote work allowance is $50 per day."),
        *make_chunks("POL-1", "2.0", "Remote work allowance is $75 per day."),
    ]
    use_identity_retrieval(monkeypatch)
    use_label(monkeypatch, "neutral")

    result = pipeline.answer_question(
        "remote work allowance",
        chunks,
        trusted_metadata_sources=[TRUSTED_SOURCE],
    )

    assert result["status"] == "HUMAN_REVIEW_REQUIRED"
    assert result["governing_document"] is None


def test_untrusted_metadata_is_visible_but_cannot_establish_authority(monkeypatch):
    chunks = make_chunks(
        "UNTRUSTED",
        "1.0",
        "The daily travel reimbursement limit is $75.",
        metadata_source="document-prose",
    )
    use_identity_retrieval(monkeypatch)
    use_label(monkeypatch, "neutral")

    result = pipeline.answer_question(
        "daily travel reimbursement limit",
        chunks,
        trusted_metadata_sources=[TRUSTED_SOURCE],
    )

    assert result["status"] == "INSUFFICIENT_EVIDENCE"
    assert result["document_versions"][0].authority_eligible is False
    assert result["citations"][0] is chunks[0]
    assert result["evidence"][0]["chunk_id"] == chunks[0].chunk_id
    assert result["validation_warnings"]


def test_inconsistent_metadata_is_excluded_from_precedence_but_kept_for_evidence(monkeypatch):
    chunks = make_chunks(
        "POL-1",
        "1.0",
        "The daily travel reimbursement limit is $50.",
        "Claims follow the daily travel reimbursement limit.",
    )
    chunks[1] = replace(chunks[1], title="Conflicting metadata title")
    use_identity_retrieval(monkeypatch)
    use_label(monkeypatch, "neutral")

    result = pipeline.answer_question(
        "daily travel reimbursement limit",
        chunks,
        trusted_metadata_sources=[TRUSTED_SOURCE],
    )

    assert result["status"] == "INSUFFICIENT_EVIDENCE"
    group = result["document_versions"][0]
    assert group.metadata_consistent is False
    assert group.authority_eligible is False
    assert len(result["evidence"]) == 2
    assert {chunk.chunk_id for chunk in result["citations"]} == {
        chunk.chunk_id for chunk in chunks
    }


@pytest.mark.parametrize("missing_field", ["document_id", "version"])
def test_missing_identity_is_retained_for_verification_not_precedence(
    monkeypatch, missing_field
):
    eligible = make_chunks("POL-1", "1.0", "The daily travel reimbursement limit is $50.")
    ungrouped = make_chunks(
        "UNKNOWN",
        "1.0",
        "The daily travel reimbursement limit is $75.",
    )[0]
    ungrouped = replace(ungrouped, **{missing_field: ""})
    chunks = [*eligible, ungrouped]
    use_identity_retrieval(monkeypatch)
    use_label(monkeypatch, "contradiction")

    result = pipeline.answer_question(
        "daily travel reimbursement limit",
        chunks,
        trusted_metadata_sources=[TRUSTED_SOURCE],
    )

    assert result["status"] == "HUMAN_REVIEW_REQUIRED"
    assert ungrouped in result["citations"]
    assert any(chunk["chunk_id"] == ungrouped.chunk_id for chunk in result["evidence"])
    assert len(result["document_versions"]) == 1
    assert result["document_versions"][0].document_id == "POL-1"


def test_numeric_discrepancies_across_versions_include_chunk_references(monkeypatch):
    chunks = [
        *make_chunks("POL-1", "1.0", "The daily travel reimbursement limit is $50."),
        *make_chunks("POL-2", "2.0", "The daily travel reimbursement limit is $75."),
    ]
    use_identity_retrieval(monkeypatch)
    use_label(monkeypatch, "neutral")

    result = pipeline.answer_question(
        "daily travel reimbursement limit",
        chunks,
        trusted_metadata_sources=[TRUSTED_SOURCE],
    )

    assert result["numeric_status"] == "discrepancy"
    claims = result["numeric_discrepancies"][0]["claims"]
    assert {claim["chunk_id"] for claim in claims} == {
        chunk.chunk_id for chunk in chunks
    }
    assert {claim["version"] for claim in claims} == {"1.0", "2.0"}
    assert all(claim["source_file"] and claim["page_start"] for claim in claims)


def test_citations_are_original_chunk_objects(monkeypatch):
    chunks = make_chunks(
        "POL-1",
        "1.0",
        "First travel reimbursement evidence.",
        "Second travel reimbursement evidence.",
    )
    use_identity_retrieval(monkeypatch)

    result = pipeline.answer_question(
        "travel reimbursement evidence",
        chunks,
        trusted_metadata_sources=[TRUSTED_SOURCE],
    )

    assert len(result["citations"]) == 2
    assert all(
        any(citation is original for original in chunks)
        for citation in result["citations"]
    )


@pytest.mark.parametrize(
    ("question", "expected_status", "expected_document", "conflict"),
    [
        (DEMO_QUESTIONS[0], "RESOLVED", "HR-002", True),
        (DEMO_QUESTIONS[2], "HUMAN_REVIEW_REQUIRED", None, True),
    ],
)
def test_synthetic_demo_scenarios_remain_unchanged(
    monkeypatch, question, expected_status, expected_document, conflict
):
    monkeypatch.setattr(
        pipeline,
        "retrieve",
        lambda question, documents, top_k=5: (documents, "test retrieval"),
    )
    monkeypatch.setattr(
        pipeline,
        "analyze_conflicts",
        lambda *args, **kwargs: {
            "conflict": conflict,
            "status": "contradiction",
            "message": "Test contradiction.",
            "observed_labels": ["contradiction"],
            "candidate_pair_count": 1,
            "comparisons": [],
        },
    )

    result = pipeline.answer_question(question, DEMO_DOCUMENTS)

    assert result["status"] == expected_status
    assert result["governing_document"] == expected_document
    assert result["conflict_detected"] is conflict
    assert "document_versions" not in result
    assert "citations" not in result
