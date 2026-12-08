from pathlib import Path

from streamlit.testing.v1 import AppTest

from truthguard.demo_data import (
    DEMO_DOCUMENTS,
    DEMO_QUESTIONS,
    DEMO_QUESTION_CATEGORIES,
)
from truthguard import pipeline


APP_PATH = Path(__file__).parents[1] / "app.py"


def fake_result(question, documents):
    return {
        "status": "RESOLVED",
        "answer": f"Evidence-based result for: {question}",
        "governing_document": "HR-001",
        "reason": "The selected demo evidence supports this result.",
        "conflict_detected": False,
        "verification_method": "Mock verification",
        "evidence": [documents[0]],
        "checks": ["retrieved matching evidence"],
        "nli_status": "neutral",
        "numeric_status": "no_claims",
    }


def test_question_library_is_categorized_and_backwards_compatible():
    categorized_questions = [
        question
        for questions in DEMO_QUESTION_CATEGORIES.values()
        for question in questions
    ]

    assert len(categorized_questions) == 13
    assert len(set(categorized_questions)) == len(categorized_questions)
    assert DEMO_QUESTIONS[:3] == [
        "What is the daily travel reimbursement limit for a full-time employee?",
        "Does the proposed $90 travel limit apply now?",
        "How many weeks of paid parental leave do eligible primary caregivers receive?",
    ]
    assert set(categorized_questions) == set(DEMO_QUESTIONS)


def test_custom_question_reaches_pipeline_and_shows_document_citation(monkeypatch):
    calls = []

    def answer(question, documents):
        calls.append((question, documents))
        return fake_result(question, documents)

    monkeypatch.setattr(pipeline, "answer_question", answer)
    app = AppTest.from_file(str(APP_PATH)).run()
    app.radio[0].set_value("Custom question").run()
    app.text_input[0].set_value("What is the daily reimbursement limit?").run()
    app.button[0].click().run()

    assert len(calls) == 1
    assert calls[0][0] == "What is the daily reimbursement limit?"
    assert calls[0][1] is DEMO_DOCUMENTS
    assert any("HR-001 · Travel Reimbursement Policy v1.0" in item.label for item in app.expander)
    assert any("Numeric check" in item.value for item in app.markdown)


def test_predefined_question_uses_same_pipeline_entry_point(monkeypatch):
    calls = []

    def answer(question, documents):
        calls.append((question, documents))
        return fake_result(question, documents)

    monkeypatch.setattr(pipeline, "answer_question", answer)
    app = AppTest.from_file(str(APP_PATH)).run()
    app.selectbox[0].set_value("Policy conflicts and supersession").run()
    selected_question = "Which travel amendment supersedes HR-001?"
    app.selectbox[1].set_value(selected_question).run()
    app.button[0].click().run()

    assert calls == [(selected_question, DEMO_DOCUMENTS)]
    assert any(
        f"Evidence-based result for: {selected_question}" in item.value
        for item in app.markdown
    )


def test_empty_custom_question_is_rejected_without_pipeline_call(monkeypatch):
    calls = []
    monkeypatch.setattr(
        pipeline,
        "answer_question",
        lambda *args, **kwargs: calls.append(args),
    )
    app = AppTest.from_file(str(APP_PATH)).run()
    app.radio[0].set_value("Custom question").run()
    app.text_input[0].set_value("   ").run()
    app.button[0].click().run()

    assert calls == []
    assert any("Enter a question before verifying." in item.value for item in app.warning)


def test_pipeline_error_is_shown_without_crashing_app(monkeypatch):
    def fail(question, documents):
        raise RuntimeError("controlled pipeline failure")

    monkeypatch.setattr(pipeline, "answer_question", fail)
    app = AppTest.from_file(str(APP_PATH)).run()
    app.radio[0].set_value("Custom question").run()
    app.text_input[0].set_value("What is the daily reimbursement limit?").run()
    app.button[0].click().run()

    assert not app.exception
    assert any("controlled pipeline failure" in item.value for item in app.error)


def test_unresolved_case_without_conflict_is_not_labelled_as_a_conflict(monkeypatch):
    result = fake_result("out of scope", DEMO_DOCUMENTS)
    result.update(
        {
            "status": "HUMAN_REVIEW_REQUIRED",
            "answer": None,
            "conflict_detected": False,
        }
    )
    monkeypatch.setattr(pipeline, "answer_question", lambda *args: result)
    app = AppTest.from_file(str(APP_PATH)).run()
    app.button[0].click().run()

    assert any(
        "No unique applicable source was established" in item.value
        for item in app.warning
    )
    assert not any("Conflict unresolved" in item.value for item in app.warning)


def test_repeated_custom_submissions_process_new_question_without_stale_result(
    monkeypatch,
):
    calls = []

    def answer(question, documents):
        calls.append(question)
        return fake_result(question, documents)

    monkeypatch.setattr(pipeline, "answer_question", answer)
    app = AppTest.from_file(str(APP_PATH)).run()
    app.radio[0].set_value("Custom question").run()
    app.text_input[0].set_value("First question").run()
    app.button[0].click().run()
    assert any("Evidence-based result for: First question" in item.value for item in app.markdown)

    app.text_input[0].set_value("Second question").run()
    assert not any("Evidence-based result for:" in item.value for item in app.markdown)
    app.button[0].click().run()

    assert calls == ["First question", "Second question"]
    assert any("Evidence-based result for: Second question" in item.value for item in app.markdown)
