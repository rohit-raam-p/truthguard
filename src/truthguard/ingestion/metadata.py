from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Iterable, Mapping


ACCEPTED_STATUSES = frozenset({"approved", "published", "draft"})
REQUIRED_FIELDS = frozenset(
    {
        "document_id",
        "version",
        "title",
        "status",
        "owner",
        "scope",
        "effective_from",
        "effective_to",
        "supersedes",
        "metadata_source",
        "metadata_verified",
    }
)


class MetadataValidationError(ValueError):
    """Raised when structured metadata is missing, invalid, or untrusted."""


@dataclass(frozen=True)
class DocumentMetadata:
    document_id: str
    version: str
    title: str
    status: str
    owner: str
    scope: str
    effective_from: date
    effective_to: date | None
    supersedes: tuple[str, ...]
    metadata_source: str
    metadata_verified: bool


def _required_string(metadata: Mapping[str, Any], field: str) -> str:
    value = metadata.get(field)
    if not isinstance(value, str) or not value.strip():
        raise MetadataValidationError(f"{field} must be a non-empty string")
    return value.strip()


def _parse_date(value: Any, field: str, *, optional: bool = False) -> date | None:
    if value is None and optional:
        return None
    if isinstance(value, datetime):
        raise MetadataValidationError(f"{field} must be a date, not a datetime")
    if isinstance(value, date):
        return value
    if not isinstance(value, str):
        raise MetadataValidationError(f"{field} must be an ISO date (YYYY-MM-DD)")
    try:
        parsed = date.fromisoformat(value)
    except ValueError as error:
        raise MetadataValidationError(
            f"{field} must be a valid ISO date (YYYY-MM-DD)"
        ) from error
    if parsed.isoformat() != value:
        raise MetadataValidationError(f"{field} must use YYYY-MM-DD format")
    return parsed


def validate_metadata(
    metadata: Mapping[str, Any],
    trusted_metadata_sources: Iterable[str],
) -> DocumentMetadata:
    if not isinstance(metadata, Mapping):
        raise MetadataValidationError("Structured metadata must be a mapping")

    missing = REQUIRED_FIELDS - metadata.keys()
    if missing:
        raise MetadataValidationError(f"Missing metadata fields: {sorted(missing)}")

    metadata_source = _required_string(metadata, "metadata_source")
    trusted_sources = {
        source.strip()
        for source in trusted_metadata_sources
        if isinstance(source, str) and source.strip()
    }
    if metadata_source not in trusted_sources:
        raise MetadataValidationError(
            f"Metadata source {metadata_source!r} is not in the trusted source allow-list"
        )
    metadata_verified = metadata.get("metadata_verified")
    if metadata_verified is not True:
        raise MetadataValidationError(
            "metadata_verified must be True before metadata can be used for authority decisions"
        )

    document_id = _required_string(metadata, "document_id")
    version = _required_string(metadata, "version")
    title = _required_string(metadata, "title")
    status = _required_string(metadata, "status").casefold()
    if status not in ACCEPTED_STATUSES:
        raise MetadataValidationError(
            f"status must be one of {sorted(ACCEPTED_STATUSES)}"
        )

    owner = _required_string(metadata, "owner")
    scope = _required_string(metadata, "scope")
    effective_from = _parse_date(metadata.get("effective_from"), "effective_from")
    effective_to = _parse_date(metadata.get("effective_to"), "effective_to", optional=True)
    if effective_to is not None and effective_to < effective_from:
        raise MetadataValidationError("effective_to must not be earlier than effective_from")

    supersedes_value = metadata.get("supersedes")
    if not isinstance(supersedes_value, (list, tuple, set, frozenset)):
        raise MetadataValidationError("supersedes must be a collection of document IDs")
    supersedes = []
    for superseded_id in supersedes_value:
        if not isinstance(superseded_id, str) or not superseded_id.strip():
            raise MetadataValidationError("supersedes entries must be non-empty strings")
        supersedes.append(superseded_id.strip())
    if document_id in supersedes:
        raise MetadataValidationError("A document cannot supersede itself")

    return DocumentMetadata(
        document_id=document_id,
        version=version,
        title=title,
        status=status,
        owner=owner,
        scope=scope,
        effective_from=effective_from,
        effective_to=effective_to,
        supersedes=tuple(sorted(set(supersedes))),
        metadata_source=metadata_source,
        metadata_verified=True,
    )
