from typing import NamedTuple

from supportops.evaluation.answer_models import AnswerEvaluationRecord, AnswerReview


class AbstentionMetrics(NamedTuple):
    total_queries: int
    answerable_queries: int
    unanswerable_queries: int
    correct_abstentions: int
    false_abstentions: int
    missed_abstentions: int
    decision_accuracy: float
    correct_abstention_rate: float | None
    false_abstention_rate: float | None


def calculate_abstention_metrics(
    records: list[AnswerEvaluationRecord],
) -> AbstentionMetrics:
    if not records:
        raise ValueError("At least one evaluation record is required")

    answerable_queries = 0
    unanswerable_queries = 0
    correct_abstentions = 0
    false_abstentions = 0
    missed_abstentions = 0

    for record in records:
        expected_abstention = record.case.expected_behavior == "abstention"
        actual_abstention = record.decision.abstention_reason is not None

        if expected_abstention:
            unanswerable_queries += 1
            if actual_abstention:
                correct_abstentions += 1
            else:
                missed_abstentions += 1
        else:
            answerable_queries += 1
            if actual_abstention:
                false_abstentions += 1

    total_queries = len(records)
    correct_decisions = total_queries - false_abstentions - missed_abstentions
    decision_accuracy = correct_decisions / total_queries
    correct_abstention_rate = (
        correct_abstentions / unanswerable_queries if unanswerable_queries else None
    )
    false_abstention_rate = false_abstentions / answerable_queries if answerable_queries else None

    return AbstentionMetrics(
        total_queries=total_queries,
        answerable_queries=answerable_queries,
        unanswerable_queries=unanswerable_queries,
        correct_abstentions=correct_abstentions,
        false_abstentions=false_abstentions,
        missed_abstentions=missed_abstentions,
        decision_accuracy=decision_accuracy,
        correct_abstention_rate=correct_abstention_rate,
        false_abstention_rate=false_abstention_rate,
    )


class AnswerQualityMetrics(NamedTuple):
    reviewed_answers: int
    required_fact_coverage: float | None
    factual_correctness: float | None
    groundedness: float | None
    citation_accuracy: float | None
    citation_coverage: float | None


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def calculate_answer_quality(
    records: list[AnswerEvaluationRecord],
    reviews: list[AnswerReview],
) -> AnswerQualityMetrics:
    if not records:
        raise ValueError("At least one evaluation record is required")

    if len({record.case.id for record in records}) != len(records):
        raise ValueError("Duplicate evaluation case ID")

    by_id = {review.case_id: review for review in reviews}
    if len(by_id) != len(reviews):
        raise ValueError("Duplicate review ID")

    required_facts = 0
    for record in records:
        case = record.case
        required_facts += len(case.required_facts)
        if record.decision.abstention_reason is not None:
            continue

        review = by_id.pop(case.id, None)
        if review is None:
            raise ValueError(f"Missing review for {case.id}")
        if review.correct_required_facts > len(case.required_facts):
            raise ValueError(f"Too many correct required facts for {case.id}")

    if by_id:
        raise ValueError(f"Unexpected reviews: {sorted(by_id)}")

    claims = sum(r.total_claims for r in reviews)
    citations = sum(r.total_citations for r in reviews)

    return AnswerQualityMetrics(
        reviewed_answers=len(reviews),
        required_fact_coverage=_ratio(
            sum(r.correct_required_facts for r in reviews), required_facts
        ),
        factual_correctness=_ratio(sum(not r.has_factual_error for r in reviews), len(reviews)),
        groundedness=_ratio(sum(r.supported_claims for r in reviews), claims),
        citation_accuracy=_ratio(sum(r.correct_citations for r in reviews), citations),
        citation_coverage=_ratio(sum(r.cited_claims for r in reviews), claims),
    )
