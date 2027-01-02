import pytest
from pydantic import ValidationError

from supportops.answers.models import AnswerDecision
from supportops.answers.validator import AnswerValidator
from supportops.context.models import ContextResult
from supportops.evaluation.answer_metrics import (
    calculate_abstention_metrics,
    calculate_answer_quality,
)
from supportops.evaluation.answer_models import AnswerEvaluationRecord, AnswerReview
from supportops.evaluation.models import EvaluationCase
from tests.factories import make_hit, make_llm_result


def make_record(
    case_id: str, *, answerable: bool = True, refused: bool = False
) -> AnswerEvaluationRecord:
    case = EvaluationCase(
        id=case_id,
        split="dev",
        question="How do I reset my password?",
        expected_behavior="answer" if answerable else "abstention",
        expected_sources=["account/password.md"] if answerable else [],
        required_facts=["Use the reset link"] if answerable else [],
    )
    result = make_llm_result("Use the reset link." if refused else "Use the reset link. [Source 1]")
    decision = (
        AnswerValidator.abstain("missing_citations")
        if refused
        else AnswerDecision(answer=result.answer, sources=["Source 1: account/password.md"])
    )
    return AnswerEvaluationRecord(
        case=case,
        context=ContextResult(
            text="Use the reset link.",
            selected_hits=[make_hit("Use the reset link.")],
            token_count=5,
        ),
        decision=decision,
        llm_result=result,
        top_k=1,
        max_distance=0.6,
        latency_ms=10,
    )


def make_review(case_id: str, *, facts: int = 1, supported: int = 1) -> AnswerReview:
    return AnswerReview(
        case_id=case_id,
        correct_required_facts=facts,
        total_claims=1,
        supported_claims=supported,
        cited_claims=1,
        total_citations=1,
        correct_citations=1,
        has_factual_error=False,
    )


def test_abstention_uses_final_decision_and_class_denominators() -> None:
    records = [
        make_record("a"),
        make_record("b"),
        make_record("c", refused=True),
        make_record("d", answerable=False),
        make_record("e", answerable=False, refused=True),
    ]
    result = calculate_abstention_metrics(records)
    assert result.decision_accuracy == pytest.approx(3 / 5)
    assert result.correct_abstention_rate == pytest.approx(1 / 2)
    assert result.false_abstention_rate == pytest.approx(1 / 3)
    assert result.missed_abstentions == 1


def test_absent_class_has_no_rate() -> None:
    metrics = calculate_abstention_metrics([make_record("a")])
    assert metrics.correct_abstention_rate is None
    assert metrics.false_abstention_rate == 0


def test_empty_evaluation_has_no_decision_accuracy() -> None:
    with pytest.raises(ValueError):
        calculate_abstention_metrics([])


def test_quality_uses_separate_fact_answer_claim_and_citation_totals() -> None:
    records = [make_record("a"), make_record("b", refused=True), make_record("c", answerable=False)]
    partial = AnswerReview(
        case_id="c",
        correct_required_facts=0,
        total_claims=3,
        supported_claims=2,
        cited_claims=1,
        total_citations=2,
        correct_citations=1,
        has_factual_error=True,
    )
    scores = calculate_answer_quality(records, [partial, make_review("a")])
    assert scores.reviewed_answers == 2
    assert scores.required_fact_coverage == pytest.approx(1 / 2)
    assert scores.factual_correctness == pytest.approx(1 / 2)
    assert scores.groundedness == pytest.approx(3 / 4)
    assert scores.citation_accuracy == pytest.approx(2 / 3)
    assert scores.citation_coverage == pytest.approx(2 / 4)


def test_all_refusals_leave_claim_metrics_undefined() -> None:
    scores = calculate_answer_quality([make_record("a", refused=True)], [])
    assert scores.required_fact_coverage == 0
    assert scores.groundedness is None
    assert scores.citation_accuracy is None
    assert scores.factual_correctness is None


@pytest.mark.parametrize(
    "reviews",
    [
        [],
        [make_review("a"), make_review("a")],
        [make_review("a", facts=2)],
        [make_review("a"), make_review("b")],
    ],
    ids=["missing", "duplicate", "excess-facts", "review-for-refusal"],
)
def test_invalid_annotations_cannot_produce_scores(reviews: list[AnswerReview]) -> None:
    with pytest.raises(ValueError):
        calculate_answer_quality([make_record("a"), make_record("b", refused=True)], reviews)


def test_impossible_claim_count_rejected() -> None:
    with pytest.raises(ValidationError):
        make_review("a", supported=2)
