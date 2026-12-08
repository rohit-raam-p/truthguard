from __future__ import annotations

import re
from typing import Any, Iterable

from .nli import DEFAULT_MODEL_ID, classify_pairs


_STOP_WORDS = {
    "about", "after", "all", "also", "and", "are", "daily", "does", "during",
    "employees", "employee", "for", "from", "full", "get", "how", "into", "is",
    "limit", "many", "may", "more", "only", "policy", "receive", "receives",
    "the", "their", "this", "those", "what", "when", "where", "which", "with",
    "weeks", "week", "years", "year", "days", "day",
}


def _terms(text: str) -> set[str]:
    return {
        term.lower()
        for term in re.findall(r"[a-z]{3,}", text.lower())
        if term.lower() not in _STOP_WORDS
    }


def _document_text(document: dict[str, Any]) -> str:
    title = document.get("title", "")
    text = document.get("text", "")
    return " ".join(value for value in (title, text) if isinstance(value, str))


def _scope_compatible(first: dict[str, Any], second: dict[str, Any]) -> bool:
    first_scope = first.get("scope")
    second_scope = second.get("scope")
    if isinstance(first_scope, str) and first_scope.strip() and isinstance(second_scope, str) and second_scope.strip():
        return first_scope.strip().casefold() == second_scope.strip().casefold()
    return True


def _same_document_version(first: dict[str, Any], second: dict[str, Any]) -> bool:
    first_id = first.get("document_id")
    second_id = second.get("document_id")
    if not isinstance(first_id, str) or first_id != second_id:
        return False
    first_version = first.get("version")
    second_version = second.get("version")
    return (
        not isinstance(first_version, str)
        or not first_version.strip()
        or not isinstance(second_version, str)
        or not second_version.strip()
        or first_version == second_version
    )


def _chunk_provenance(document: dict[str, Any], prefix: str) -> dict[str, Any]:
    return {
        f"{prefix}_{field}": document.get(field)
        for field in (
            "version",
            "chunk_id",
            "source_file",
            "page_start",
            "page_end",
            "paragraph_start",
            "paragraph_end",
            "char_start",
            "char_end",
        )
    }


def _candidate_document_pairs(
    question: str,
    documents: Iterable[dict[str, Any]],
) -> list[tuple[int, int, set[str]]]:
    documents = list(documents)
    question_terms = _terms(question)
    pairs = []
    for first_index, first in enumerate(documents):
        first_terms = _terms(_document_text(first))
        for second_index in range(first_index + 1, len(documents)):
            second = documents[second_index]
            if _same_document_version(first, second):
                continue
            if not _scope_compatible(first, second):
                continue
            shared_terms = first_terms & _terms(_document_text(second))
            relevant_terms = shared_terms & question_terms
            if relevant_terms:
                pairs.append((first_index, second_index, relevant_terms))
    return pairs


def analyze_conflicts(
    question: str,
    documents: Iterable[dict[str, Any]],
    model_id: str = DEFAULT_MODEL_ID,
) -> dict[str, Any]:
    """Analyze short, single-topic evidence; long multi-topic documents need prior segmentation."""
    documents = list(documents)
    candidate_pairs = _candidate_document_pairs(question, documents)
    model_inputs = []
    provenance = []
    for first_index, second_index, topic_terms in candidate_pairs:
        first = documents[first_index]
        second = documents[second_index]
        for premise_index, hypothesis_index in (
            (first_index, second_index),
            (second_index, first_index),
        ):
            premise_document = documents[premise_index]
            hypothesis_document = documents[hypothesis_index]
            model_inputs.append(
                (
                    str(premise_document.get("text", "")),
                    str(hypothesis_document.get("text", "")),
                )
            )
            provenance.append(
                {
                    "premise_document_id": premise_document.get("document_id"),
                    "hypothesis_document_id": hypothesis_document.get("document_id"),
                    "premise_document_index": premise_index,
                    "hypothesis_document_index": hypothesis_index,
                    "topic_terms": sorted(topic_terms),
                    **_chunk_provenance(premise_document, "premise"),
                    **_chunk_provenance(hypothesis_document, "hypothesis"),
                }
            )

    predictions = classify_pairs(model_inputs, model_id=model_id) if model_inputs else []
    comparisons = []
    for source, prediction in zip(provenance, predictions):
        comparisons.append({**source, **prediction})

    observed_labels = sorted({item["predicted_label"] for item in comparisons})
    contradiction_found = any(
        item["predicted_label"] == "contradiction"
        for item in comparisons
    )
    if contradiction_found:
        status = "contradiction"
        message = "NLI detected a contradiction between relevant evidence documents."
    elif not observed_labels:
        status = "no_relevant_pairs"
        message = "No relevant, scope-compatible evidence document pairs were available for NLI."
    elif observed_labels == ["entailment"]:
        status = "entailment"
        message = "Relevant evidence pairs were predicted to entail one another; no NLI contradiction was detected."
    elif observed_labels == ["neutral"]:
        status = "neutral"
        message = "Relevant evidence pairs were predicted neutral; no NLI contradiction was detected."
    else:
        status = "mixed"
        message = "Relevant evidence produced mixed NLI labels without a contradiction."

    return {
        "conflict": contradiction_found,
        "status": status,
        "message": message,
        "observed_labels": observed_labels,
        "candidate_pair_count": len(candidate_pairs),
        "comparisons": comparisons,
    }


def detect_conflict(question: str, documents: Iterable[dict[str, Any]]) -> tuple[bool, str]:
    """Return whether relevant evidence contains an NLI contradiction and its explanation."""
    analysis = analyze_conflicts(question, documents)
    return analysis["conflict"], analysis["message"]
