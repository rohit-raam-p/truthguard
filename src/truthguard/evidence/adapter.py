from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Iterable, Mapping

from truthguard.ingestion.chunker import EvidenceChunk
from truthguard.ingestion.metadata import (
    DocumentMetadata,
    MetadataValidationError,
    validate_metadata,
)


_METADATA_FIELDS = (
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
)


@dataclass(frozen=True)
class DocumentVersionGroup:
    document_id: str
    version: str
    metadata: Mapping[str, object] | None
    metadata_values: Mapping[str, tuple[object, ...]]
    validated_metadata: DocumentMetadata | None
    aggregated_text: str
    chunks: tuple[EvidenceChunk, ...]
    original_chunks: tuple[EvidenceChunk, ...]
    authority_eligible: bool
    metadata_consistent: bool
    conflicting_chunk_ids: tuple[str, ...]
    validation_warnings: tuple[str, ...]

    def to_precedence_document(self) -> dict[str, object]:
        """Return one validated document-version record for precedence evaluation."""
        if not self.authority_eligible or self.validated_metadata is None:
            raise ValueError(
                f"Document version {self.document_id!r}/{self.version!r} "
                "is not eligible for precedence evaluation"
            )

        metadata = self.validated_metadata
        return {
            "document_id": metadata.document_id,
            "version": metadata.version,
            "title": metadata.title,
            "status": metadata.status,
            "owner": metadata.owner,
            "scope": metadata.scope,
            "effective_from": metadata.effective_from.isoformat(),
            "effective_to": (
                metadata.effective_to.isoformat() if metadata.effective_to else None
            ),
            "supersedes": list(metadata.supersedes),
            "metadata_source": metadata.metadata_source,
            "metadata_verified": metadata.metadata_verified,
            "text": self.aggregated_text,
        }


@dataclass(frozen=True)
class AdaptedEvidence:
    groups: tuple[DocumentVersionGroup, ...]
    ungrouped_chunks: tuple[EvidenceChunk, ...]
    validation_warnings: tuple[str, ...]

    @property
    def document_version_groups(self) -> tuple[DocumentVersionGroup, ...]:
        return self.groups

    @property
    def verification_chunks(self) -> tuple[EvidenceChunk, ...]:
        """Return unique grouped evidence plus all ungrouped evidence."""
        grouped = tuple(chunk for group in self.groups for chunk in group.chunks)
        return (*grouped, *self.ungrouped_chunks)

    @property
    def precedence_documents(self) -> tuple[dict[str, object], ...]:
        """Return validated records only; untrusted groups are never authority inputs."""
        return tuple(
            group.to_precedence_document()
            for group in self.groups
            if group.authority_eligible
        )


def _chunk_order(chunk: EvidenceChunk) -> tuple[object, ...]:
    return (
        chunk.source_file.casefold(),
        chunk.page_start if chunk.page_start is not None else -1,
        chunk.paragraph_start if chunk.paragraph_start is not None else -1,
        chunk.char_start,
        chunk.char_end,
        chunk.chunk_id,
        chunk.text,
        repr(_metadata_snapshot(chunk)),
    )


def _metadata_snapshot(chunk: EvidenceChunk) -> dict[str, object]:
    return {field: getattr(chunk, field) for field in _METADATA_FIELDS}


def _distinct_values(values: Iterable[object]) -> tuple[object, ...]:
    distinct: list[object] = []
    for value in values:
        if not any(value == existing for existing in distinct):
            distinct.append(value)
    return tuple(sorted(distinct, key=repr))


def _deduplicate_chunks(
    chunks: tuple[EvidenceChunk, ...],
) -> tuple[tuple[EvidenceChunk, ...], tuple[str, ...], tuple[str, ...]]:
    by_id: dict[str, list[EvidenceChunk]] = {}
    for chunk in chunks:
        by_id.setdefault(chunk.chunk_id, []).append(chunk)

    unique_chunks: list[EvidenceChunk] = []
    conflicting_ids: list[str] = []
    warnings: list[str] = []
    for chunk_id in sorted(by_id):
        id_chunks = by_id[chunk_id]
        contents = {chunk.text for chunk in id_chunks}
        if len(contents) > 1:
            conflicting_ids.append(chunk_id)
            warnings.append(
                f"Chunk ID {chunk_id!r} has conflicting content; all variants were retained."
            )
            unique_chunks.extend(id_chunks)
            continue

        unique_chunks.append(min(id_chunks, key=_chunk_order))
        if len(id_chunks) > 1:
            warnings.append(
                f"Duplicate chunk ID {chunk_id!r} with identical content was deduplicated."
            )

    unique_chunks.sort(key=_chunk_order)
    return tuple(unique_chunks), tuple(conflicting_ids), tuple(warnings)


def _build_group(
    document_id: str,
    version: str,
    source_chunks: list[EvidenceChunk],
    trusted_sources: tuple[str, ...],
) -> DocumentVersionGroup:
    original_chunks = tuple(sorted(source_chunks, key=_chunk_order))
    snapshots = [_metadata_snapshot(chunk) for chunk in source_chunks]
    metadata_values = MappingProxyType(
        {
            field: _distinct_values(snapshot[field] for snapshot in snapshots)
            for field in _METADATA_FIELDS
        }
    )
    metadata_consistent = all(len(values) == 1 for values in metadata_values.values())
    warnings: list[str] = []
    metadata: Mapping[str, object] | None = None
    validated_metadata: DocumentMetadata | None = None

    if metadata_consistent:
        common_metadata = {field: values[0] for field, values in metadata_values.items()}
        metadata = MappingProxyType(common_metadata)
        try:
            candidate_metadata = validate_metadata(common_metadata, trusted_sources)
            if (
                candidate_metadata.document_id != document_id
                or candidate_metadata.version != version
            ):
                warnings.append(
                    "Validated metadata identity differs from the original group key; "
                    "the group is not eligible for authority decisions."
                )
            else:
                validated_metadata = candidate_metadata
        except MetadataValidationError as error:
            warnings.append(f"Authority metadata is ineligible: {error}")
    else:
        inconsistent_fields = [
            field for field, values in metadata_values.items() if len(values) > 1
        ]
        warnings.append(
            "Metadata differs across chunks for: "
            + ", ".join(inconsistent_fields)
            + ". No single metadata value was selected."
        )

    chunks, conflicting_chunk_ids, deduplication_warnings = _deduplicate_chunks(
        original_chunks
    )
    warnings.extend(deduplication_warnings)
    if conflicting_chunk_ids:
        warnings.append(
            "Conflicting chunk content makes this document version unsuitable "
            "for precedence evaluation."
        )

    aggregated_text = "\n".join(chunk.text for chunk in chunks)
    authority_eligible = (
        metadata_consistent
        and validated_metadata is not None
        and not conflicting_chunk_ids
    )
    return DocumentVersionGroup(
        document_id=document_id,
        version=version,
        metadata=metadata,
        metadata_values=metadata_values,
        validated_metadata=validated_metadata,
        aggregated_text=aggregated_text,
        chunks=chunks,
        original_chunks=original_chunks,
        authority_eligible=authority_eligible,
        metadata_consistent=metadata_consistent,
        conflicting_chunk_ids=conflicting_chunk_ids,
        validation_warnings=tuple(warnings),
    )


def adapt_retrieved_chunks(
    chunks: Iterable[EvidenceChunk],
    trusted_metadata_sources: Iterable[str],
) -> AdaptedEvidence:
    """Group retrieved chunks by document version without upgrading metadata trust."""
    trusted_sources = tuple(trusted_metadata_sources)
    grouped: dict[tuple[str, str], list[EvidenceChunk]] = {}
    ungrouped: list[EvidenceChunk] = []
    warnings: list[str] = []

    for chunk in chunks:
        if not isinstance(chunk, EvidenceChunk):
            raise TypeError("chunks must contain EvidenceChunk instances")
        document_id = chunk.document_id
        version = chunk.version
        if (
            not isinstance(document_id, str)
            or not document_id.strip()
            or not isinstance(version, str)
            or not version.strip()
        ):
            ungrouped.append(chunk)
            missing = []
            if not isinstance(document_id, str) or not document_id.strip():
                missing.append("document_id")
            if not isinstance(version, str) or not version.strip():
                missing.append("version")
            warnings.append(
                f"Chunk {chunk.chunk_id!r} is ungrouped because it lacks "
                + " and ".join(missing)
                + "; it is not eligible for precedence evaluation."
            )
            continue
        grouped.setdefault((document_id, version), []).append(chunk)

    groups = tuple(
        _build_group(
            document_id,
            version,
            grouped[(document_id, version)],
            trusted_sources,
        )
        for document_id, version in sorted(grouped)
    )
    ungrouped.sort(key=_chunk_order)
    return AdaptedEvidence(
        groups=groups,
        ungrouped_chunks=tuple(ungrouped),
        validation_warnings=tuple(warnings),
    )
