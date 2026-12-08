import pytest

from truthguard.verification.nli import classify_pair


pytestmark = pytest.mark.real_model


def test_cached_real_model_classifies_controlled_pairs():
    results = [
        classify_pair("Employees receive $50 per day.", "Employees receive $75 per day."),
        classify_pair("Employees receive $75 per day.", "Employees receive $75 per day."),
        classify_pair("Employees receive $75 per day.", "Employees may work remotely."),
    ]

    assert [result["predicted_label"] for result in results] == [
        "contradiction",
        "entailment",
        "neutral",
    ]
    assert all(
        sum(
            result[key]
            for key in ("contradiction_score", "entailment_score", "neutral_score")
        )
        == pytest.approx(1.0, abs=1e-5)
        for result in results
    )
