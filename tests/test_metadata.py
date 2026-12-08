from datetime import date

import pytest

from truthguard.ingestion.metadata import (
    ACCEPTED_STATUSES,
    MetadataValidationError,
    validate_metadata,
)


TRUSTED_SOURCE = "manifest://hr-policy-registry"


def metadata(**updates):
    values = {
        "document_id": "HR-001",
        "version": "1.0",
        "title": "Travel policy",
        "status": "approved",
        "owner": "Human Resources",
        "scope": "All full-time employees",
        "effective_from": "2025-01-01",
        "effective_to": None,
        "supersedes": [],
        "metadata_source": TRUSTED_SOURCE,
        "metadata_verified": True,
    }
    values.update(updates)
    return values


def validate(value):
    return validate_metadata(value, [TRUSTED_SOURCE])


def test_valid_metadata_is_normalized_and_origin_retained():
    result = validate(metadata())

    assert result.document_id == "HR-001"
    assert result.effective_from == date(2025, 1, 1)
    assert result.effective_to is None
    assert result.metadata_source == TRUSTED_SOURCE
    assert result.metadata_verified is True


def test_missing_metadata_is_rejected():
    value = metadata()
    value.pop("owner")

    with pytest.raises(MetadataValidationError, match="Missing metadata"):
        validate(value)


@pytest.mark.parametrize(
    "field,value",
    [
        ("effective_from", "2025-02-30"),
        ("effective_from", "01/01/2025"),
        ("effective_to", "not-a-date"),
    ],
)
def test_invalid_date_formats_are_rejected(field, value):
    with pytest.raises(MetadataValidationError, match=field):
        validate(metadata(**{field: value}))


def test_invalid_effective_date_range_is_rejected():
    with pytest.raises(MetadataValidationError, match="earlier"):
        validate(metadata(effective_from="2025-02-01", effective_to="2025-01-31"))


@pytest.mark.parametrize("status", sorted(ACCEPTED_STATUSES))
def test_all_accepted_statuses_are_preserved_without_equating_them(status):
    result = validate(metadata(status=status))

    assert result.status == status


def test_published_is_not_rewritten_as_approved():
    result = validate(metadata(status="published"))

    assert result.status == "published"


def test_untrusted_origin_is_rejected():
    with pytest.raises(MetadataValidationError, match="trusted source"):
        validate(metadata(metadata_source="upload-form://unverified"))


@pytest.mark.parametrize("verified", [False, 1, None])
def test_unverified_metadata_is_rejected(verified):
    with pytest.raises(MetadataValidationError, match="metadata_verified"):
        validate(metadata(metadata_verified=verified))


def test_approval_or_supersession_text_does_not_replace_metadata_fields():
    supplied = metadata(
        status="draft",
        supersedes=[],
        text="This document is approved and supersedes HR-000.",
    )

    result = validate(supplied)

    assert result.status == "draft"
    assert result.supersedes == ()
