from collections.abc import Callable
from itertools import product
from statistics import fmean
from typing import NamedTuple

from supportops.evaluation.metrics import mean_reciprocal_rank, score_at_k
from supportops.evaluation.models import EvaluationCase
from supportops.retrieval.relevance import filter_relevant_hits
from supportops.storage.models import SearchHit


class RetrievalResult(NamedTuple):
    k: int
    max_distance: float | None
    queries: int
    mean_recall: float
    mrr: float
    avg_chunks: float


def evaluate_dev_retrieval(
    cases: list[EvaluationCase],
    retrieve: Callable[[str, int], list[SearchHit]],
) -> list[RetrievalResult]:
    ks = (1, 3, 5, 10)
    thresholds = (0.4, 0.5, 0.6, 0.7, None)

    rankings = [
        (case.expected_sources, retrieve(case.question, max(ks)))
        for case in cases
        if case.split == "dev" and case.expected_behavior == "answer"
    ]

    if not rankings:
        raise ValueError("No answerable dev cases")

    results = []

    for k, threshold in product(ks, thresholds):
        scores = []
        counts = []

        for expected, hits in rankings:
            selected = hits[:k]

            if threshold is not None:
                selected = filter_relevant_hits(selected, threshold)

            sources = [hit.chunk.source for hit in selected]

            scores.append(score_at_k(expected, sources, k))
            counts.append(len(selected))

        results.append(
            RetrievalResult(
                k=k,
                max_distance=threshold,
                queries=len(scores),
                mean_recall=fmean(score.recall for score in scores),
                mrr=mean_reciprocal_rank(scores),
                avg_chunks=fmean(counts),
            )
        )

    return results
