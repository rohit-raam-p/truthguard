import pytest

from truthguard import pipeline
from truthguard.verification.nli import NLIModelLoadError


def make_documents():
    return [
        {
            "document_id": "A",
            "title": "Travel reimbursement",
            "text": "The daily travel reimbursement limit is $50.",
            "scope": "All employees",
            "status": "approved",
            "effective_from": "2025-01-01",
            "effective_to": None,
            "supersedes": [],
        }
    ]


def stub_precedence(question, documents):
    return {
        "status": "HUMAN_REVIEW_REQUIRED",
        "answer": None,
        "governing_document": None,
        "reason": "No authority selected.",
        "checks": [],
    }


def test_pipeline_keeps_numeric_discrepancy_separate_from_nli_conflict(monkeypatch):
    docs = make_documents()
    monkeypatch.setattr(pipeline, "retrieve", lambda *args, **kwargs: (docs, "test"))
    monkeypatch.setattr(
        pipeline,
        "analyze_conflicts",
        lambda *args, **kwargs: {
            "conflict": False,
            "status": "entailment",
            "comparisons": [],
            "observed_labels": ["entailment"],
        },
    )
    monkeypatch.setattr(
        pipeline,
        "find_numeric_discrepancies",
        lambda *args, **kwargs: {
            "status": "discrepancy",
            "discrepancies": [{"kind": "money"}],
            "claims": [],
        },
    )
    monkeypatch.setattr(pipeline, "resolve_precedence", stub_precedence)

    result = pipeline.answer_question("travel reimbursement limit", docs)

    assert result["conflict_detected"] is False
    assert result["nli_status"] == "entailment"
    assert result["numeric_status"] == "discrepancy"
    assert result["numeric_discrepancies"] == [{"kind": "money"}]
    assert result["status"] == "HUMAN_REVIEW_REQUIRED"


@pytest.mark.parametrize("label", ["entailment", "neutral", "contradiction"])
def test_pipeline_preserves_each_nli_outcome(monkeypatch, label):
    docs = make_documents()
    monkeypatch.setattr(pipeline, "retrieve", lambda *args, **kwargs: (docs, "test"))
    monkeypatch.setattr(
        pipeline,
        "analyze_conflicts",
        lambda *args, **kwargs: {
            "conflict": label == "contradiction",
            "status": label,
            "comparisons": [],
            "observed_labels": [label],
        },
    )
    monkeypatch.setattr(
        pipeline,
        "find_numeric_discrepancies",
        lambda *args, **kwargs: {"status": "no_claims", "discrepancies": [], "claims": []},
    )
    monkeypatch.setattr(pipeline, "resolve_precedence", stub_precedence)

    result = pipeline.answer_question("travel reimbursement limit", docs)

    assert result["nli_status"] == label
    assert result["conflict_detected"] is (label == "contradiction")


def test_pipeline_reports_model_error_and_continues_numeric_and_precedence(monkeypatch):
    docs = make_documents()
    calls = []
    monkeypatch.setattr(pipeline, "retrieve", lambda *args, **kwargs: (docs, "test"))

    def fail_nli(*args, **kwargs):
        raise NLIModelLoadError("model not available")

    monkeypatch.setattr(pipeline, "analyze_conflicts", fail_nli)
    monkeypatch.setattr(
        pipeline,
        "find_numeric_discrepancies",
        lambda *args, **kwargs: {
            "status": "discrepancy",
            "discrepancies": [{"kind": "money"}],
            "claims": [],
        },
    )

    def precedence(*args, **kwargs):
        calls.append("precedence")
        return stub_precedence(*args, **kwargs)

    monkeypatch.setattr(pipeline, "resolve_precedence", precedence)

    result = pipeline.answer_question("travel reimbursement limit", docs)

    assert result["nli_status"] == "model_error"
    assert result["verification_error"] == "model not available"
    assert result["conflict_detected"] is False
    assert result["numeric_status"] == "discrepancy"
    assert calls == ["precedence"]
