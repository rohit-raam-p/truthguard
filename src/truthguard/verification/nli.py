from __future__ import annotations

from functools import lru_cache
import math
import re
from typing import Any, Mapping, Sequence


DEFAULT_MODEL_ID = "cross-encoder/nli-deberta-v3-base"
EXPECTED_LABELS = {"contradiction", "entailment", "neutral"}


class NLIError(RuntimeError):
    """Base error for NLI model loading and inference failures."""


class NLIModelLoadError(NLIError):
    """The configured model or tokenizer could not be loaded or validated."""


class NLIInferenceError(NLIError):
    """The model failed to produce valid NLI probabilities."""


class NLIClassifier:
    def __init__(
        self,
        model_id: str,
        classifier: Any,
        id2label: Mapping[int | str, str],
    ) -> None:
        self.model_id = model_id
        self.classifier = classifier
        self.id2label = {str(index): label.strip().lower() for index, label in id2label.items()}
        configured_labels = set(self.id2label.values())
        missing_labels = EXPECTED_LABELS - configured_labels
        if missing_labels:
            raise NLIModelLoadError(
                f"Model {model_id!r} is missing expected NLI labels: {sorted(missing_labels)}"
            )

    def predict(
        self,
        pairs: Sequence[tuple[str, str] | Mapping[str, str]],
    ) -> list[dict[str, Any]]:
        normalized_pairs = _normalize_pairs(pairs)
        if not normalized_pairs:
            return []

        model_inputs = [
            {"text": premise, "text_pair": hypothesis}
            for premise, hypothesis in normalized_pairs
        ]
        try:
            outputs = self.classifier(model_inputs)
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            raise NLIInferenceError(
                f"NLI inference failed for model {self.model_id!r}: {error}"
            ) from error

        per_pair_outputs = _normalize_outputs(outputs, len(normalized_pairs))
        results = []
        for (premise, hypothesis), label_scores in zip(normalized_pairs, per_pair_outputs):
            scores = _read_scores(label_scores, self.model_id, self.id2label)
            predicted_label = max(scores, key=scores.get)
            results.append(
                {
                    "premise": premise,
                    "hypothesis": hypothesis,
                    "predicted_label": predicted_label,
                    "contradiction_score": scores["contradiction"],
                    "entailment_score": scores["entailment"],
                    "neutral_score": scores["neutral"],
                }
            )
        return results


def _normalize_pairs(
    pairs: Sequence[tuple[str, str] | Mapping[str, str]],
) -> list[tuple[str, str]]:
    if isinstance(pairs, (str, bytes)):
        raise TypeError("pairs must be a sequence of premise-hypothesis pairs")

    normalized = []
    for index, pair in enumerate(pairs):
        if isinstance(pair, Mapping):
            premise = pair.get("premise", pair.get("text"))
            hypothesis = pair.get("hypothesis", pair.get("text_pair"))
        elif isinstance(pair, (tuple, list)) and len(pair) == 2:
            premise, hypothesis = pair
        else:
            raise ValueError(f"Pair {index} must contain exactly a premise and hypothesis")
        if not isinstance(premise, str) or not isinstance(hypothesis, str):
            raise TypeError(f"Pair {index} premise and hypothesis must be strings")
        if not premise.strip() or not hypothesis.strip():
            raise ValueError(f"Pair {index} premise and hypothesis must not be empty")
        normalized.append((premise, hypothesis))
    return normalized


def _normalize_outputs(outputs: Any, expected_count: int) -> list[list[Mapping[str, Any]]]:
    if not isinstance(outputs, list):
        raise NLIInferenceError("NLI pipeline returned an unexpected output type")

    if expected_count == 1 and outputs and isinstance(outputs[0], Mapping):
        return [outputs]
    if len(outputs) != expected_count or any(not isinstance(item, list) for item in outputs):
        raise NLIInferenceError(
            f"NLI pipeline returned {len(outputs)} outputs for {expected_count} input pairs"
        )
    return outputs


def _read_scores(
    label_scores: Sequence[Mapping[str, Any]],
    model_id: str,
    id2label: Mapping[str, str],
) -> dict[str, float]:
    scores: dict[str, float] = {}
    configured_labels = set(id2label.values())
    for item in label_scores:
        if not isinstance(item, Mapping):
            raise NLIInferenceError("NLI pipeline returned a malformed label result")
        label = item.get("label")
        score = item.get("score")
        if not isinstance(label, str):
            raise NLIInferenceError("NLI pipeline returned a result without a label")
        label = label.strip().lower()
        indexed_label = re.fullmatch(r"label[_\s-]?(\d+)", label)
        if indexed_label:
            label = id2label.get(indexed_label.group(1), label)
        elif label not in configured_labels:
            raise NLIInferenceError(
                f"Model {model_id!r} returned label {label!r}, not present in its configuration"
            )
        if label not in EXPECTED_LABELS:
            raise NLIInferenceError(
                f"Model {model_id!r} returned unexpected NLI label {label!r}"
            )
        if label in scores:
            raise NLIInferenceError(f"Model {model_id!r} returned duplicate label {label!r}")
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise NLIInferenceError(f"Model {model_id!r} returned a non-numeric score")
        probability = float(score)
        if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise NLIInferenceError(f"Model {model_id!r} returned a score outside [0, 1]")
        scores[label] = probability

    if set(scores) != configured_labels.intersection(EXPECTED_LABELS):
        missing = EXPECTED_LABELS - set(scores)
        raise NLIInferenceError(
            f"Model {model_id!r} did not return all expected NLI labels: {sorted(missing)}"
        )
    return scores


@lru_cache(maxsize=4)
def load_classifier(model_id: str = DEFAULT_MODEL_ID) -> NLIClassifier:
    try:
        from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, pipeline
    except ImportError as error:
        raise NLIModelLoadError("Transformers is required to load the NLI model") from error

    try:
        config = AutoConfig.from_pretrained(model_id)
        id2label = config.id2label
        configured_labels = {str(label).strip().lower() for label in id2label.values()}
        missing_labels = EXPECTED_LABELS - configured_labels
        if missing_labels:
            raise NLIModelLoadError(
                f"Model {model_id!r} is missing expected NLI labels: {sorted(missing_labels)}"
            )
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForSequenceClassification.from_pretrained(model_id, config=config)
        classifier = pipeline(
            "text-classification",
            model=model,
            tokenizer=tokenizer,
            top_k=None,
        )
    except NLIModelLoadError:
        raise
    except (OSError, RuntimeError, ValueError) as error:
        raise NLIModelLoadError(
            f"Could not load NLI model {model_id!r}: {error}"
        ) from error
    return NLIClassifier(model_id, classifier, id2label)


def classify_pairs(
    pairs: Sequence[tuple[str, str] | Mapping[str, str]],
    model_id: str = DEFAULT_MODEL_ID,
) -> list[dict[str, Any]]:
    normalized_pairs = _normalize_pairs(pairs)
    if not normalized_pairs:
        return []
    return load_classifier(model_id).predict(normalized_pairs)


def classify_pair(
    premise: str,
    hypothesis: str,
    model_id: str = DEFAULT_MODEL_ID,
) -> dict[str, Any]:
    return classify_pairs([(premise, hypothesis)], model_id=model_id)[0]
