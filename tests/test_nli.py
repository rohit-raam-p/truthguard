from types import SimpleNamespace

import pytest

from truthguard import verification
from truthguard.verification import nli


LABELS = {"0": "contradiction", "1": "entailment", "2": "neutral"}


class FakePipeline:
    def __init__(self, outputs):
        self.outputs = outputs
        self.inputs = None

    def __call__(self, inputs):
        self.inputs = inputs
        return self.outputs


def make_scores(label, score=0.9):
    remaining = [name for name in ("contradiction", "entailment", "neutral") if name != label]
    return [
        {"label": label, "score": score},
        {"label": remaining[0], "score": (1 - score) / 2},
        {"label": remaining[1], "score": (1 - score) / 2},
    ]


@pytest.mark.parametrize("label", ["contradiction", "entailment", "neutral"])
def test_classifier_reads_and_returns_all_model_labels(label):
    classifier = FakePipeline([make_scores(label)])
    result = nli.NLIClassifier("fake-model", classifier, LABELS).predict(
        [("premise text", "hypothesis text")]
    )[0]

    assert result["predicted_label"] == label
    assert result["premise"] == "premise text"
    assert result["hypothesis"] == "hypothesis text"
    assert result["contradiction_score"] + result["entailment_score"] + result["neutral_score"] == pytest.approx(1)


def test_configuration_label_mapping_is_used_for_index_labels():
    swapped_labels = {"0": "neutral", "1": "contradiction", "2": "entailment"}
    classifier = FakePipeline([[{"label": "LABEL_0", "score": 0.8},
                                {"label": "LABEL_1", "score": 0.1},
                                {"label": "LABEL_2", "score": 0.1}]])

    result = nli.NLIClassifier("fake-model", classifier, swapped_labels).predict(
        [("p", "h")]
    )[0]

    assert result["predicted_label"] == "neutral"
    assert result["neutral_score"] == pytest.approx(0.8)


def test_single_pair_passes_text_pair_and_returns_one_result():
    classifier = FakePipeline([make_scores("contradiction")])
    result = nli.NLIClassifier("fake-model", classifier, LABELS).predict([("A", "B")])

    assert len(result) == 1
    assert classifier.inputs == [{"text": "A", "text_pair": "B"}]


def test_batched_pairs_return_results_in_input_order():
    classifier = FakePipeline([
        make_scores("contradiction"),
        make_scores("entailment"),
    ])
    results = nli.NLIClassifier("fake-model", classifier, LABELS).predict(
        [("A", "B"), ("B", "A")]
    )

    assert [item["predicted_label"] for item in results] == ["contradiction", "entailment"]
    assert [item["premise"] for item in results] == ["A", "B"]
    assert len(classifier.inputs) == 2


def test_empty_input_does_not_load_model():
    assert nli.classify_pairs([]) == []


@pytest.mark.parametrize(
    "pairs,error",
    [
        ("not pairs", TypeError),
        ([("premise", "")], ValueError),
        ([("premise", 3)], TypeError),
        ([("only one",)], ValueError),
    ],
)
def test_invalid_pairs_are_rejected(pairs, error):
    with pytest.raises(error):
        nli.classify_pairs(pairs)


def test_missing_expected_configuration_label_is_rejected():
    with pytest.raises(nli.NLIModelLoadError, match="missing expected"):
        nli.NLIClassifier("fake-model", FakePipeline([]), {"0": "contradiction"})


def test_model_loading_failure_is_reported(monkeypatch):
    nli.load_classifier.cache_clear()

    def fail_load(*args, **kwargs):
        raise OSError("model files unavailable")

    fake_transformers = SimpleNamespace(
        AutoConfig=SimpleNamespace(from_pretrained=fail_load),
        AutoModelForSequenceClassification=SimpleNamespace(),
        AutoTokenizer=SimpleNamespace(),
        pipeline=lambda *args, **kwargs: None,
    )
    monkeypatch.setitem(__import__("sys").modules, "transformers", fake_transformers)

    with pytest.raises(nli.NLIModelLoadError, match="model files unavailable"):
        nli.load_classifier("uncached-test-model")
    nli.load_classifier.cache_clear()


def test_model_loader_is_cached_per_model_id(monkeypatch):
    nli.load_classifier.cache_clear()
    calls = {"config": 0, "tokenizer": 0, "model": 0, "pipeline": 0}

    class Config:
        id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}

    def load_config(model_id):
        calls["config"] += 1
        return Config()

    def load_tokenizer(model_id):
        calls["tokenizer"] += 1
        return object()

    def load_model(model_id, config):
        calls["model"] += 1
        return object()

    def build_pipeline(*args, **kwargs):
        calls["pipeline"] += 1
        return FakePipeline([])

    fake_transformers = SimpleNamespace(
        AutoConfig=SimpleNamespace(from_pretrained=load_config),
        AutoModelForSequenceClassification=SimpleNamespace(from_pretrained=load_model),
        AutoTokenizer=SimpleNamespace(from_pretrained=load_tokenizer),
        pipeline=build_pipeline,
    )
    monkeypatch.setitem(__import__("sys").modules, "transformers", fake_transformers)

    first = nli.load_classifier("cached-test-model")
    second = nli.load_classifier("cached-test-model")

    assert first is second
    assert calls == {"config": 1, "tokenizer": 1, "model": 1, "pipeline": 1}
    nli.load_classifier.cache_clear()


def test_package_reexports_classifier_and_public_api():
    assert verification.classify_pair is nli.classify_pair
    assert verification.classify_pairs is nli.classify_pairs
