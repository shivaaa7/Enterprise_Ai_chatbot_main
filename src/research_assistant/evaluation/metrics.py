"""Deterministic baseline metrics for offline and CI evaluation.

These metrics make evaluation reproducible when external evaluators are not
configured. RAGAS, Promptfoo, and LangSmith adapters can augment or replace
individual scores without changing the report contracts.
"""

from __future__ import annotations

import re

from .schemas import EvaluationInput, EvaluationMetric, MetricScore

# Matches numbers with an optional decimal part and an optional magnitude suffix
# (m/b/k), or plain alphabetic words. Numbers are captured separately so that
# formatting-only differences (thousands separators, "$", spelled-out units)
# can be normalized before comparison instead of silently breaking token overlap.
_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?[mbk]?|[a-z']+")

_UNIT_WORD_RE = re.compile(r"(?<=\d)\s+(million|billion|thousand)\b")
_UNIT_WORD_TO_SUFFIX = {"million": "m", "billion": "b", "thousand": "k"}
_THOUSANDS_SEPARATOR_RE = re.compile(r"(?<=\d),(?=\d)")
_NUMBER_TOKEN_RE = re.compile(r"^(\d+(?:\.\d+)?)([mbk]?)$")

# Common function words carry no factual signal and, when a generated answer is
# much longer than its reference/context (e.g. a full multi-section report vs a
# one-sentence summary), they dilute the meaningful overlap ratio without adding
# any. Filtering them keeps scores focused on content words.
_STOPWORDS = frozenset(
    """
    a an the this that these those of in on at by for with without to from into
    onto over under above below and or but if then else so as is are was were
    be been being has have had do does did will would shall should can could
    may might must not no nor it its it's their our your my his her they we you
    he she i us them him report section summary overall based according per
    """.split()
)

DEFAULT_THRESHOLDS: dict[EvaluationMetric, float] = {
    EvaluationMetric.CORRECTNESS: 0.55,
    EvaluationMetric.FAITHFULNESS: 0.45,
    EvaluationMetric.GROUNDEDNESS: 0.45,
    EvaluationMetric.HALLUCINATION: 0.55,
    EvaluationMetric.ANSWER_RELEVANCY: 0.40,
}


def score_case(
    sample: EvaluationInput,
    thresholds: dict[EvaluationMetric, float] | None = None,
) -> list[MetricScore]:
    """Calculate all required metrics for one answer using no network calls."""
    return score_live(
        prompt=sample.case.prompt,
        answer=sample.answer,
        reference=sample.case.ground_truth or sample.case.expected_answer,
        contexts=sample.contexts,
        thresholds=thresholds,
    )


def score_live(
    *,
    prompt: str,
    answer: str,
    reference: str,
    contexts: list[str],
    thresholds: dict[EvaluationMetric, float] | None = None,
) -> list[MetricScore]:
    """Calculate all required metrics for one answer against a reference and contexts.

    Shared by dataset-driven regression evaluation (``score_case``) and live,
    per-query evaluation of the workflow's actual generated report. Token sets
    are stopword-filtered so that verbose, synthesized answers (e.g. a full
    multi-section report scored against a short reference) are not penalized
    for structural/connective words the reference simply never needed.
    """
    resolved = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    answer_tokens = _content_tokens(answer)
    reference_tokens = _content_tokens(reference)
    prompt_tokens = _content_tokens(prompt)
    context_tokens = _content_tokens(" ".join(contexts))

    # Correctness asks whether the answer *contains* the reference's facts, not
    # whether it matches the reference's length, so it is scored as reference
    # recall: the fraction of the reference's content words the answer covers.
    # A precision/F1 term would unfairly punish a longer, elaborated answer
    # (e.g. a full multi-section report) for correctly including extra detail
    # the short reference never needed.
    correctness = _coverage(reference_tokens, answer_tokens)
    relevancy = _coverage(prompt_tokens, answer_tokens)
    if context_tokens:
        groundedness = _coverage(answer_tokens, context_tokens)
        faithfulness = groundedness
        hallucination = 1.0 - _unsupported_ratio(answer_tokens, context_tokens)
        explanation_suffix = "derived from supplied retrieved contexts"
    else:
        # Without retrieved contexts, no claim can be proven against source
        # evidence. Use reference overlap as an explicit, conservative proxy.
        groundedness = correctness
        faithfulness = correctness
        hallucination = correctness
        explanation_suffix = "reference-overlap proxy; no contexts were supplied"

    values = {
        EvaluationMetric.CORRECTNESS: correctness,
        EvaluationMetric.FAITHFULNESS: faithfulness,
        EvaluationMetric.GROUNDEDNESS: groundedness,
        EvaluationMetric.HALLUCINATION: hallucination,
        EvaluationMetric.ANSWER_RELEVANCY: relevancy,
    }
    explanations = {
        EvaluationMetric.CORRECTNESS: "reference content-word recall (coverage of ground truth)",
        EvaluationMetric.FAITHFULNESS: f"answer support ratio; {explanation_suffix}",
        EvaluationMetric.GROUNDEDNESS: (
            f"answer token coverage by retrieved evidence; {explanation_suffix}"
        ),
        EvaluationMetric.HALLUCINATION: (
            f"one minus unsupported answer-token ratio; {explanation_suffix}"
        ),
        EvaluationMetric.ANSWER_RELEVANCY: "prompt-token coverage in the generated answer",
    }
    return [
        MetricScore(
            metric=metric,
            score=round(value, 4),
            threshold=resolved[metric],
            passed=value >= resolved[metric],
            source="deterministic_baseline",
            explanation=explanations[metric],
        )
        for metric, value in values.items()
    ]


def _normalize_numeric_formatting(value: str) -> str:
    """Collapse cosmetic numeric-formatting differences before tokenization.

    Report prose and structured findings express the same fact with different
    formatting (``"$43,130.00M"`` vs ``"43130.00 million"``), which would
    otherwise tokenize to entirely disjoint words and be scored as unsupported.
    """
    lowered = value.lower()
    lowered = _THOUSANDS_SEPARATOR_RE.sub("", lowered)
    return _UNIT_WORD_RE.sub(lambda match: _UNIT_WORD_TO_SUFFIX[match.group(1)], lowered)


def _canonicalize_token(token: str) -> str:
    """Reduce a numeric token to a canonical form, ignoring redundant decimals."""
    match = _NUMBER_TOKEN_RE.match(token)
    if not match:
        return token
    number_part, unit = match.groups()
    formatted = f"{float(number_part):.2f}".rstrip("0").rstrip(".")
    return f"{formatted}{unit}"


def _tokens(value: str) -> list[str]:
    normalized = _normalize_numeric_formatting(value)
    return [_canonicalize_token(token) for token in _TOKEN_RE.findall(normalized)]


def _content_tokens(value: str) -> list[str]:
    return [token for token in _tokens(value) if token not in _STOPWORDS]


def _coverage(needles: list[str], haystack: list[str]) -> float:
    if not needles:
        return 0.0
    return len(set(needles) & set(haystack)) / len(set(needles))


def _unsupported_ratio(answer: list[str], context: list[str]) -> float:
    if not answer:
        return 1.0
    supported = len(set(answer) & set(context))
    return max(0.0, (len(set(answer)) - supported) / len(set(answer)))


__all__ = ["DEFAULT_THRESHOLDS", "score_case", "score_live"]
