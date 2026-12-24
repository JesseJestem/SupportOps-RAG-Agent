from typing import cast

import pytest

from supportops.ingestion.models import Chunk
from supportops.retrieval.relevance import filter_relevant_hits
from supportops.storage.models import SearchHit


def make_hit(index: int, distance: float) -> SearchHit:
    source = f"doc_{index}.md"

    chunk = Chunk(
        chunk_id=f"{source}::0",
        document_id=source,
        title="Test",
        source=source,
        category="general",
        file_type="md",
        content="Text",
        chunk_index=0,
        start_char=0,
        end_char=4,
    )

    return SearchHit(chunk=chunk, distance=distance)


@pytest.mark.parametrize(
    "distances,threshold,expected_indices",
    [
        ([0.5, 0.8, 0.1, 0.5], 0.5, [0, 2, 3]),
        ([], 0.5, []),
        ([0.1], 0.0, []),
        ([0.1, 0.0], 0.0, [1]),
        ([2.0, 0.1], 2.0, [0, 1]),
    ],
    ids=[
        "filter-and-preserve-order",
        "empty-input",
        "all-excluded",
        "minimum-threshold",
        "maximum-threshold",
    ],
)
def test_filter_relevant_hits(
    distances: list[float],
    threshold: float,
    expected_indices: list[int],
) -> None:
    hits = [make_hit(i, distance) for i, distance in enumerate(distances)]
    original = [hit.model_dump() for hit in hits]
    expected = [hits[i] for i in expected_indices]

    result = filter_relevant_hits(hits, threshold)

    assert result == expected
    assert result is not hits
    assert [hit.model_dump() for hit in hits] == original


@pytest.mark.parametrize(
    "threshold,expected_error",
    [
        (-0.1, ValueError),
        (2.1, ValueError),
        (float("nan"), ValueError),
        (float("inf"), ValueError),
        (True, TypeError),
        ("0.5", TypeError),
    ],
    ids=[
        "below-minimum",
        "above-maximum",
        "nan",
        "infinity",
        "boolean",
        "string",
    ],
)
def test_invalid_threshold(
    threshold: object,
    expected_error: type[Exception],
) -> None:
    with pytest.raises(expected_error):
        filter_relevant_hits([], cast(float, threshold))