from statistics import fmean
from typing import NamedTuple


class QueryScore(NamedTuple):
    recall: float
    reciprocal_rank: float


def score_at_k(
    expected_sources: list[str],
    ranked_sources: list[str],
    k: int,
) -> QueryScore:
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError("k must be an integer")
    if k < 1:
        raise ValueError("k must be positive")

    expected = set(expected_sources)

    if not expected:
        raise ValueError("Expected sources cannot be empty")

    top_k = ranked_sources[:k]

    recall = len(expected.intersection(top_k)) / len(expected)

    for rank, source in enumerate(top_k, start=1):
        if source in expected:
            return QueryScore(recall, 1.0 / rank)

    return QueryScore(recall, 0.0)


def mean_reciprocal_rank(
    scores: list[QueryScore],
) -> float:
    if not scores:
        raise ValueError("At least one query score is required")

    return fmean(score.reciprocal_rank for score in scores)
