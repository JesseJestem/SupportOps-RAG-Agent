import pytest

from supportops.evaluation.metrics import (
    QueryScore,
    mean_reciprocal_rank,
    score_at_k,
)


def test_repeated_chunks_use_slots_but_count_once_for_recall() -> None:
    score = score_at_k(["A", "B"], ["A", "A", "A", "B"], k=3)
    assert score.recall == 0.5


def test_reciprocal_rank_uses_original_chunk_positions() -> None:
    score = score_at_k(["A", "B"], ["X", "X", "B", "A"], k=4)
    assert score.reciprocal_rank == pytest.approx(1 / 3)
    assert score.recall == 1.0


@pytest.mark.parametrize("ranked", [[], ["X", "A"]], ids=["empty", "outside-cutoff"])
def test_no_relevant_source_in_top_k_scores_zero(ranked: list[str]) -> None:
    score = score_at_k(["A"], ranked, k=1)
    assert score.recall == 0.0
    assert score.reciprocal_rank == 0.0


def test_missing_ground_truth_cannot_be_scored() -> None:
    with pytest.raises(ValueError):
        score_at_k([], ["A"], k=1)


def test_negative_k_cannot_silently_slice_off_last_hit() -> None:
    with pytest.raises(ValueError):
        score_at_k(["A"], ["A", "B"], k=-1)


def test_mrr_includes_queries_with_no_hits() -> None:
    scores = [
        QueryScore(recall=1.0, reciprocal_rank=1.0),
        QueryScore(recall=1.0, reciprocal_rank=0.5),
        QueryScore(recall=0.0, reciprocal_rank=0.0),
        QueryScore(recall=1.0, reciprocal_rank=0.25),
    ]

    assert mean_reciprocal_rank(scores) == 0.4375


def test_empty_evaluation_has_no_mrr() -> None:
    with pytest.raises(ValueError):
        mean_reciprocal_rank([])
