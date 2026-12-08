from __future__ import annotations

from datetime import date, datetime
import re
from typing import Any, Iterable


_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "day", "days", "does",
    "each", "effective", "employee", "employees", "for", "from", "get", "in",
    "is", "may", "of", "on", "or", "per", "policy", "receive", "receives",
    "the", "this", "to", "week", "weeks", "with", "year", "years", "month",
    "months", "paid", "eligible", "full", "time",
}
_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20,
}
_CURRENCY_SYMBOLS = {"$": "USD", "€": "EUR", "£": "GBP"}
_DURATION_TO_DAYS = {"day": 1, "week": 7, "month": 30, "year": 365}
_NUMBER = r"(?:\d+(?:,\d{3})*(?:\.\d+)?|" + "|".join(_NUMBER_WORDS) + r")"
_MONEY_RE = re.compile(
    r"(?:(?P<symbol>[$€£])\s*(?P<symbol_amount>\d+(?:,\d{3})*(?:\.\d+)?)"
    r"|(?P<code>USD|EUR|GBP)\s*(?P<code_amount>\d+(?:,\d{3})*(?:\.\d+)?)"
    r"|(?P<word_amount>\d+(?:,\d{3})*(?:\.\d+)?)\s*"
    r"(?P<currency_word>dollars?|euros?|pounds?))",
    re.IGNORECASE,
)
_DURATION_RE = re.compile(
    rf"\b({_NUMBER})\s+(days?|weeks?|months?|years?)\b",
    re.IGNORECASE,
)
_ISO_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_TEXT_DATE_RE = re.compile(
    r"\b(?:\d{1,2}\s+[A-Za-z]+\s+\d{4}|[A-Za-z]+\s+\d{1,2},?\s+\d{4})\b"
)


def _number_value(raw: str) -> float:
    if raw.lower() in _NUMBER_WORDS:
        return float(_NUMBER_WORDS[raw.lower()])
    return float(raw.replace(",", ""))


def _meaningful_terms(text: str) -> set[str]:
    return {
        term.lower()
        for term in re.findall(r"[a-z]{3,}", text.lower())
        if term.lower() not in _STOP_WORDS
    }


def _context_terms(text: str, start: int, end: int) -> set[str]:
    sentence_start = max(
        (text.rfind(mark, 0, start) for mark in ".;!?\n"),
        default=-1,
    ) + 1
    sentence_ends = [
        position
        for mark in ".;!?\n"
        if (position := text.find(mark, end)) != -1
    ]
    sentence_end = min(sentence_ends, default=len(text))
    return _meaningful_terms(text[sentence_start:sentence_end])


def _claim_context_terms(document: dict[str, Any], text: str, start: int, end: int) -> set[str]:
    title = document.get("title", "")
    title_terms = _meaningful_terms(title) if isinstance(title, str) else set()
    return _context_terms(text, start, end) | title_terms


def extract_numeric_claims(document: dict[str, Any], document_index: int = 0) -> list[dict[str, Any]]:
    text = document.get("text", "")
    if not isinstance(text, str):
        return []

    claims: list[dict[str, Any]] = []
    for match in _MONEY_RE.finditer(text):
        amount = next(
            match.group(group)
            for group in ("symbol_amount", "code_amount", "word_amount")
            if match.group(group) is not None
        )
        value = _number_value(amount)
        symbol = match.group("symbol")
        currency_code = match.group("code")
        currency_word = match.group("currency_word")
        if symbol:
            currency = _CURRENCY_SYMBOLS[symbol]
        elif currency_code:
            currency = currency_code.upper()
        else:
            currency = {
                "dollar": "USD",
                "euro": "EUR",
                "pound": "GBP",
            }[currency_word.lower().rstrip("s")]
        claims.append(
            {
                "kind": "money",
                "value": value,
                "unit": currency,
                "normalized_value": value,
                "evidence": match.group(0),
                "context_terms": _claim_context_terms(document, text, *match.span()),
                "document_id": document.get("document_id"),
                "version": document.get("version"),
                "document_index": document_index,
                "scope": document.get("scope"),
                **_claim_provenance(document, match.start(), match.end()),
            }
        )

    for match in _DURATION_RE.finditer(text):
        value = _number_value(match.group(1))
        unit = match.group(2).lower().rstrip("s")
        claims.append(
            {
                "kind": "duration",
                "value": value,
                "unit": unit,
                "normalized_value": value * _DURATION_TO_DAYS[unit],
                "evidence": match.group(0),
                "context_terms": _claim_context_terms(document, text, *match.span()),
                "document_id": document.get("document_id"),
                "version": document.get("version"),
                "document_index": document_index,
                "scope": document.get("scope"),
                **_claim_provenance(document, match.start(), match.end()),
            }
        )

    for pattern in (_ISO_DATE_RE, _TEXT_DATE_RE):
        for match in pattern.finditer(text):
            parsed_date = _parse_date(match.group(0))
            if parsed_date is None:
                continue
            claims.append(
                {
                    "kind": "date",
                    "value": parsed_date.isoformat(),
                    "unit": "date",
                    "normalized_value": parsed_date.isoformat(),
                    "evidence": match.group(0),
                    "context_terms": _claim_context_terms(document, text, *match.span()),
                    "document_id": document.get("document_id"),
                    "version": document.get("version"),
                    "document_index": document_index,
                    "scope": document.get("scope"),
                    **_claim_provenance(document, match.start(), match.end()),
                }
            )
    return claims


def _claim_provenance(
    document: dict[str, Any],
    match_start: int,
    match_end: int,
) -> dict[str, Any]:
    return {
        "chunk_id": document.get("chunk_id"),
        "source_file": document.get("source_file"),
        "page_start": document.get("page_start"),
        "page_end": document.get("page_end"),
        "paragraph_start": document.get("paragraph_start"),
        "paragraph_end": document.get("paragraph_end"),
        "char_start": (
            document.get("char_start", 0) + match_start
            if isinstance(document.get("char_start", 0), int)
            else match_start
        ),
        "char_end": (
            document.get("char_start", 0) + match_end
            if isinstance(document.get("char_start", 0), int)
            else match_end
        ),
    }


def _parse_date(value: str) -> date | None:
    try:
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            return date.fromisoformat(value)
        for date_format in ("%d %B %Y", "%d %b %Y", "%B %d, %Y", "%B %d %Y", "%b %d, %Y", "%b %d %Y"):
            try:
                return datetime.strptime(value, date_format).date()
            except ValueError:
                continue
    except ValueError:
        return None
    return None


def _scope_relation(first: dict[str, Any], second: dict[str, Any]) -> str | None:
    first_scope = first.get("scope")
    second_scope = second.get("scope")
    if isinstance(first_scope, str) and first_scope.strip() and isinstance(second_scope, str) and second_scope.strip():
        if first_scope.strip().casefold() != second_scope.strip().casefold():
            return None
        return "matched"
    return "unknown"


def _query_terms(question: str) -> set[str]:
    return _meaningful_terms(question)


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


def find_numeric_discrepancies(
    question: str,
    documents: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    """Compare local numeric claims; intended for concise, single-topic policy statements."""
    documents = list(documents)
    claims = [
        claim
        for index, document in enumerate(documents)
        for claim in extract_numeric_claims(document, index)
    ]
    discrepancies: list[dict[str, Any]] = []
    query_terms = _query_terms(question)

    for first_index, first in enumerate(claims):
        for second in claims[first_index + 1:]:
            if first["document_index"] == second["document_index"]:
                continue
            if _same_document_version(first, second):
                continue
            if first["kind"] != second["kind"]:
                continue
            if first["kind"] != "duration" and first["unit"] != second["unit"]:
                continue
            if first["normalized_value"] == second["normalized_value"]:
                continue
            scope_status = _scope_relation(first, second)
            if scope_status is None:
                continue
            shared_topic = first["context_terms"] & second["context_terms"]
            if not shared_topic:
                continue
            if query_terms and not (shared_topic & query_terms):
                continue
            discrepancies.append(
                {
                    "kind": first["kind"],
                    "unit": (
                        "day-equivalent"
                        if first["kind"] == "duration"
                        else first["unit"]
                    ),
                    "topic_terms": sorted(shared_topic),
                    "scope_status": scope_status,
                    "claims": [
                        {key: value for key, value in first.items() if key != "context_terms"},
                        {key: value for key, value in second.items() if key != "context_terms"},
                    ],
                    "note": "Values differ; this component does not determine which value is authoritative.",
                }
            )

    return {
        "status": "discrepancy" if discrepancies else ("claims_found" if claims else "no_claims"),
        "claims": claims,
        "discrepancies": discrepancies,
    }
