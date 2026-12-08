from truthguard.verification.numeric import (
    extract_numeric_claims,
    find_numeric_discrepancies,
)


def document(document_id, text, scope="All employees"):
    return {"document_id": document_id, "text": text, "scope": scope}


def test_numeric_discrepancy_returns_claims_and_does_not_choose_authority():
    result = find_numeric_discrepancies(
        "travel reimbursement limit",
        [
            document("A", "The daily travel reimbursement limit is $50."),
            document("B", "The daily travel reimbursement limit is $75."),
        ],
    )

    assert result["status"] == "discrepancy"
    assert len(result["discrepancies"]) == 1
    discrepancy = result["discrepancies"][0]
    assert {claim["value"] for claim in discrepancy["claims"]} == {50.0, 75.0}
    assert "does not determine" in discrepancy["note"]


def test_equal_numeric_values_are_consistent():
    result = find_numeric_discrepancies(
        "travel reimbursement limit",
        [
            document("A", "The daily travel reimbursement limit is $50."),
            document("B", "The daily travel reimbursement limit is $50."),
        ],
    )

    assert result["status"] == "claims_found"
    assert result["discrepancies"] == []


def test_duration_units_are_compared_using_normalized_days():
    equal = find_numeric_discrepancies(
        "parental leave duration",
        [
            document("A", "Primary caregivers receive 1 week of parental leave."),
            document("B", "Primary caregivers receive 7 days of parental leave."),
        ],
    )
    different = find_numeric_discrepancies(
        "parental leave duration",
        [
            document("A", "Primary caregivers receive 1 week of parental leave."),
            document("B", "Primary caregivers receive 10 days of parental leave."),
        ],
    )

    assert equal["discrepancies"] == []
    assert different["discrepancies"][0]["unit"] == "day-equivalent"


def test_date_discrepancies_use_document_topic_context():
    result = find_numeric_discrepancies(
        "travel reimbursement effective date",
        [
            {
                "document_id": "A",
                "title": "Travel reimbursement policy",
                "text": "Effective date: 2025-01-01.",
            },
            {
                "document_id": "B",
                "title": "Travel reimbursement policy",
                "text": "Effective date: 2026-01-01.",
            },
        ],
    )

    assert result["discrepancies"][0]["kind"] == "date"
    assert {claim["value"] for claim in result["discrepancies"][0]["claims"]} == {
        "2025-01-01",
        "2026-01-01",
    }


def test_different_scopes_are_not_compared():
    result = find_numeric_discrepancies(
        "travel reimbursement limit",
        [
            document("A", "The daily travel reimbursement limit is $50.", "Sales only"),
            document("B", "The daily travel reimbursement limit is $75.", "Engineering only"),
        ],
    )

    assert result["discrepancies"] == []


def test_missing_metadata_is_preserved_as_unknown_scope():
    result = find_numeric_discrepancies(
        "travel reimbursement limit",
        [
            {"text": "The daily travel reimbursement limit is $50."},
            {"text": "The daily travel reimbursement limit is $75."},
        ],
    )

    discrepancy = result["discrepancies"][0]
    assert discrepancy["scope_status"] == "unknown"
    assert all(claim["document_id"] is None for claim in discrepancy["claims"])


def test_extracts_money_duration_and_dates():
    claims = extract_numeric_claims(
        {
            "document_id": "A",
            "text": (
                "The travel reimbursement limit is $50. "
                "Primary caregivers receive sixteen weeks of paid parental leave. "
                "The policy is effective 1 January 2026."
            ),
        }
    )

    assert [(claim["kind"], claim["value"]) for claim in claims] == [
        ("money", 50.0),
        ("duration", 16.0),
        ("date", "2026-01-01"),
    ]


def test_extracts_currency_codes_and_currency_words():
    claims = extract_numeric_claims(
        {
            "text": "The grant limit is USD 50. The travel budget is 75 dollars.",
        }
    )

    assert [(claim["value"], claim["unit"]) for claim in claims] == [
        (50.0, "USD"),
        (75.0, "USD"),
    ]
