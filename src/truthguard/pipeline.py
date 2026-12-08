from __future__ import annotations

from typing import Iterable

from .evidence.adapter import AdaptedEvidence, adapt_retrieved_chunks
from .ingestion.chunker import EvidenceChunk
from .retrieval.engine import retrieve
from .verification.conflict import analyze_conflicts
from .verification.nli import NLIError
from .verification.numeric import find_numeric_discrepancies
from .precedence.engine import resolve_precedence


def _chunk_record(chunk: EvidenceChunk) -> dict[str, object]:
    return {
        "document_id": chunk.document_id,
        "version": chunk.version,
        "title": chunk.title,
        "status": chunk.status,
        "owner": chunk.owner,
        "scope": chunk.scope,
        "effective_from": chunk.effective_from,
        "effective_to": chunk.effective_to,
        "supersedes": chunk.supersedes,
        "metadata_source": chunk.metadata_source,
        "metadata_verified": chunk.metadata_verified,
        "source_file": chunk.source_file,
        "file_type": chunk.file_type,
        "page_start": chunk.page_start,
        "page_end": chunk.page_end,
        "paragraph_start": chunk.paragraph_start,
        "paragraph_end": chunk.paragraph_end,
        "chunk_id": chunk.chunk_id,
        "char_start": chunk.char_start,
        "char_end": chunk.char_end,
        "text": chunk.text,
    }


def _chunk_citations(adapted: AdaptedEvidence) -> tuple[EvidenceChunk, ...]:
    grouped = tuple(
        chunk for group in adapted.groups for chunk in group.original_chunks
    )
    return (*grouped, *adapted.ungrouped_chunks)


def _conflict_is_authoritatively_resolved(
    nli_analysis: dict[str, object],
    precedence_documents: list[dict[str, object]],
    winner_id: str | None,
) -> bool:
    if not winner_id:
        return False
    by_chunk_id = {
        (str(document["document_id"]), str(document["version"]), chunk_id): document
        for document in precedence_documents
        for chunk_id in document.get("_chunk_ids", ())
    }
    comparisons = nli_analysis.get("comparisons", [])
    if not isinstance(comparisons, list) or not comparisons:
        return False
    for comparison in comparisons:
        if not isinstance(comparison, dict) or comparison.get("predicted_label") != "contradiction":
            continue
        premise_document = by_chunk_id.get(
            (
                str(comparison.get("premise_document_id")),
                str(comparison.get("premise_version")),
                comparison.get("premise_chunk_id"),
            )
        )
        hypothesis_document = by_chunk_id.get(
            (
                str(comparison.get("hypothesis_document_id")),
                str(comparison.get("hypothesis_version")),
                comparison.get("hypothesis_chunk_id"),
            )
        )
        if premise_document is None or hypothesis_document is None:
            return False
        if premise_document.get("document_id") == winner_id:
            winner, other = premise_document, hypothesis_document
        elif hypothesis_document.get("document_id") == winner_id:
            winner, other = hypothesis_document, premise_document
        else:
            return False
        supersedes = winner.get("supersedes", ())
        if other.get("document_id") not in supersedes:
            return False
    return True


def _adapted_precedence_documents(
    adapted: AdaptedEvidence,
) -> list[dict[str, object]]:
    documents = list(adapted.precedence_documents)
    chunks_by_group = {
        (group.document_id, group.version): group.chunks
        for group in adapted.groups
        if group.authority_eligible
    }
    for document in documents:
        key = (str(document["document_id"]), str(document["version"]))
        document["_chunk_ids"] = tuple(
            chunk.chunk_id for chunk in chunks_by_group[key]
        )
    return documents


def _review_unresolved_chunk_conflict(
    decision: dict[str, object],
    nli_analysis: dict[str, object],
    precedence_documents: list[dict[str, object]],
    *,
    ingested_path: bool,
) -> dict[str, object]:
    if ingested_path and decision.get("status") == "RESOLVED":
        winner_id = decision.get("governing_document")
        matching_versions = [
            document
            for document in precedence_documents
            if document.get("document_id") == winner_id
        ]
        if len(matching_versions) > 1:
            return {
                **decision,
                "status": "HUMAN_REVIEW_REQUIRED",
                "answer": None,
                "governing_document": None,
                "reason": (
                    "Precedence returned a document ID shared by multiple eligible "
                    "versions; the selected version is ambiguous and requires review."
                ),
                "checks": list(decision.get("checks", []))
                + ["Document ID maps to multiple eligible versions."],
            }
    if (
        ingested_path
        and nli_analysis.get("conflict")
        and decision.get("status") == "RESOLVED"
        and not _conflict_is_authoritatively_resolved(
            nli_analysis,
            precedence_documents,
            decision.get("governing_document"),
        )
    ):
        return {
            **decision,
            "status": "HUMAN_REVIEW_REQUIRED",
            "answer": None,
            "governing_document": None,
            "reason": (
                "Contradictory chunk-level evidence is not resolved by a verified "
                "supersession relationship; human review is required."
            ),
            "checks": list(decision.get("checks", []))
            + ["Contradictory chunk evidence lacks verified supersession."],
        }
    return decision


def answer_question(
    question,
    all_documents,
    *,
    trusted_metadata_sources: Iterable[str] = (),
):
    source_documents = list(all_documents)
    chunk_path = bool(source_documents) and all(
        isinstance(document, EvidenceChunk) for document in source_documents
    )
    if any(isinstance(document, EvidenceChunk) for document in source_documents) and not chunk_path:
        raise TypeError("all_documents must not mix EvidenceChunk and synthetic document records")

    adapted = None
    if chunk_path:
        retrieval_documents = []
        for chunk in source_documents:
            record = _chunk_record(chunk)
            record["_source_chunk"] = chunk
            retrieval_documents.append(record)
        retrieved, retrieval_method = retrieve(question, retrieval_documents, top_k=6)
        retrieved_chunks = [document["_source_chunk"] for document in retrieved]
        adapted = adapt_retrieved_chunks(
            retrieved_chunks,
            trusted_metadata_sources=trusted_metadata_sources,
        )
        verification_documents = [
            _chunk_record(chunk) for chunk in adapted.verification_chunks
        ]
        precedence_documents = _adapted_precedence_documents(adapted)
        docs = verification_documents
    else:
        docs, retrieval_method = retrieve(question, source_documents, top_k=6)
        precedence_documents = docs

    if not docs:
        return {
            "status":"INSUFFICIENT_EVIDENCE","answer":None,"governing_document":None,
            "reason":"No relevant evidence was retrieved. TruthGuard abstains rather than inventing an answer.",
            "conflict_detected":False,"verification_method":"Not run","evidence":[],
            "checks":[f"Retrieval: {retrieval_method}"],
            "nli_status":"not_run","nli_results":[],"numeric_status":"no_claims",
            "numeric_discrepancies":[],"verification_error":None
        }

    verification_error = None
    try:
        nli_analysis = analyze_conflicts(question, docs)
    except NLIError as error:
        nli_analysis = {
            "conflict": False,
            "status": "model_error",
            "message": "NLI model could not complete verification.",
            "observed_labels": [],
            "candidate_pair_count": 0,
            "comparisons": [],
        }
        verification_error = str(error)
    numeric_analysis = find_numeric_discrepancies(question, docs)
    conflict = nli_analysis["conflict"]
    verification_method = (
        "NLI model error; deterministic numeric verification available"
        if verification_error
        else "DeBERTa NLI with separate numeric discrepancy verification"
    )
    decision = resolve_precedence(question, precedence_documents)
    decision = _review_unresolved_chunk_conflict(
        decision,
        nli_analysis,
        precedence_documents,
        ingested_path=chunk_path,
    )
    winner_id = decision.get("governing_document")
    winner = next(
        (d for d in precedence_documents if d["document_id"] == winner_id),
        None,
    )

    # Only show an answer for a resolved case, and extract the matching policy sentence.
    answer = None
    if decision["status"] == "RESOLVED" and winner:
        text = winner["text"]
        if "daily travel reimbursement limit is" in text.lower():
            import re
            m = re.search(r"daily travel reimbursement limit is ([^.]+)", text, re.I)
            answer = m.group(1) if m else None
        elif "parental leave" in question.lower():
            answer = text
        else:
            answer = text

    result = {
        "status":decision["status"],
        "answer":answer,
        "governing_document":winner_id,
        "reason":decision["reason"],
        "conflict_detected":conflict,
        "verification_method":verification_method,
        "evidence":docs,
        "checks":[f"Retrieval: {retrieval_method}"] + decision["checks"],
        "nli_status":nli_analysis["status"],
        "nli_results":nli_analysis["comparisons"],
        "nli_observed_labels":nli_analysis["observed_labels"],
        "numeric_status":numeric_analysis["status"],
        "numeric_discrepancies":numeric_analysis["discrepancies"],
        "numeric_claims":numeric_analysis["claims"],
        "verification_error":verification_error,
    }
    if adapted is not None:
        result.update(
            {
                "document_versions": adapted.groups,
                "citations": _chunk_citations(adapted),
                "validation_warnings": adapted.validation_warnings
                + tuple(
                    warning
                    for group in adapted.groups
                    for warning in group.validation_warnings
                ),
            }
        )
    return result
