from truthguard.verification import conflict


def document(document_id, title, text, scope="All employees"):
    return {
        "document_id": document_id,
        "title": title,
        "text": text,
        "scope": scope,
    }


def prediction(premise, hypothesis, label):
    return {
        "premise": premise,
        "hypothesis": hypothesis,
        "predicted_label": label,
        "contradiction_score": 0.9 if label == "contradiction" else 0.05,
        "entailment_score": 0.9 if label == "entailment" else 0.05,
        "neutral_score": 0.9 if label == "neutral" else 0.05,
    }


def test_contradiction_is_conflict_with_document_provenance(monkeypatch):
    calls = []

    def fake_classify(pairs, model_id):
        calls.extend(pairs)
        return [prediction(*pair, "contradiction") for pair in pairs]

    monkeypatch.setattr(conflict, "classify_pairs", fake_classify)
    docs = [
        document("A", "Travel reimbursement", "The travel reimbursement limit is $50."),
        document("B", "Travel reimbursement", "The travel reimbursement limit is $75."),
    ]

    analysis = conflict.analyze_conflicts("travel reimbursement limit", docs)

    assert analysis["conflict"] is True
    assert analysis["status"] == "contradiction"
    assert analysis["candidate_pair_count"] == 1
    assert len(calls) == 2
    assert {item["premise_document_id"] for item in analysis["comparisons"]} == {"A", "B"}


def test_entailment_and_neutral_are_not_conflicts(monkeypatch):
    for label in ("entailment", "neutral"):
        monkeypatch.setattr(
            conflict,
            "classify_pairs",
            lambda pairs, model_id, label=label: [
                prediction(*pair, label) for pair in pairs
            ],
        )
        docs = [
            document("A", "Travel reimbursement", "The travel reimbursement limit is $50."),
            document("B", "Travel reimbursement", "The travel reimbursement limit is $50."),
        ]

        assert conflict.detect_conflict("travel reimbursement limit", docs)[0] is False


def test_unrelated_documents_are_not_compared(monkeypatch):
    def should_not_be_called(*args, **kwargs):
        raise AssertionError("NLI should not run for unrelated documents")

    monkeypatch.setattr(conflict, "classify_pairs", should_not_be_called)
    docs = [
        document("A", "Travel reimbursement", "The travel reimbursement limit is $50."),
        document("B", "Remote work", "Employees may work remotely on Fridays."),
    ]

    result = conflict.analyze_conflicts("travel reimbursement", docs)

    assert result["candidate_pair_count"] == 0
    assert result["status"] == "no_relevant_pairs"
    assert result["conflict"] is False


def test_different_scopes_are_not_compared(monkeypatch):
    def should_not_be_called(*args, **kwargs):
        raise AssertionError("NLI should not compare distinct scopes")

    monkeypatch.setattr(conflict, "classify_pairs", should_not_be_called)
    docs = [
        document("A", "Travel reimbursement", "The travel reimbursement limit is $50.", "Sales only"),
        document("B", "Travel reimbursement", "The travel reimbursement limit is $75.", "Engineering only"),
    ]

    result = conflict.analyze_conflicts("travel reimbursement", docs)

    assert result["candidate_pair_count"] == 0


def test_missing_metadata_is_handled_and_provenance_kept(monkeypatch):
    monkeypatch.setattr(
        conflict,
        "classify_pairs",
        lambda pairs, model_id: [prediction(*pair, "contradiction") for pair in pairs],
    )
    docs = [
        {"text": "The travel reimbursement limit is $50."},
        {"text": "The travel reimbursement limit is $75."},
    ]

    result = conflict.analyze_conflicts("travel reimbursement", docs)

    assert result["conflict"] is True
    comparison = result["comparisons"][0]
    assert comparison["premise_document_index"] in (0, 1)
    assert comparison["premise_document_id"] is None


def test_nli_model_error_propagates_from_conflict_analysis(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("model error")

    monkeypatch.setattr(conflict, "classify_pairs", fail)
    docs = [
        document("A", "Travel reimbursement", "The travel reimbursement limit is $50."),
        document("B", "Travel reimbursement", "The travel reimbursement limit is $75."),
    ]

    import pytest

    with pytest.raises(RuntimeError, match="model error"):
        conflict.analyze_conflicts("travel reimbursement", docs)
