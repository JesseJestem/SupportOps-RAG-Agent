from typing import cast

import pytest

from supportops.ingestion.models import Chunk
from supportops.retrieval.relevance import filter_relevant_hits
from supportops.storage.models import SearchHit


def make_hit(
    index: int,
    distance: float,
) -> SearchHit:
    content = f"Document content {index}"

    chunk = Chunk(
        chunk_id=f"document_{index}.md::0",
        document_id=f"document_{index}.md",
        title=f"Document {index}",
        source=f"document_{index}.md",
        category="general",
        file_type="md",
        content=content,
        chunk_index=0,
        start_char=0,
        end_char=len(content),
    )

    return SearchHit(
        chunk=chunk,
        distance=distance,
    )


@pytest.fixture
def hits() -> list[SearchHit]:
    return [
        make_hit(0, 0.1),
        make_hit(1, 0.3),
        make_hit(2, 0.5),
        make_hit(3, 0.7),
        make_hit(4, 0.9),
    ]


def test_filter_relevant_hits(
    hits: list[SearchHit],
) -> None:
    result = filter_relevant_hits(hits, 0.5)

    assert result == hits[:3]


def test_exclude_irrelevant_hits(
    hits: list[SearchHit],
) -> None:
    result = filter_relevant_hits(hits, 0.4)

    assert result == hits[:2]


def test_include_exact_threshold() -> None:
    hit = make_hit(0, 0.5)

    assert filter_relevant_hits([hit], 0.5) == [hit]


def test_empty_hits() -> None:
    assert filter_relevant_hits([], 0.5) == []


def test_all_hits_excluded(
    hits: list[SearchHit],
) -> None:
    assert filter_relevant_hits(hits, 0.05) == []


def test_all_hits_accepted(
    hits: list[SearchHit],
) -> None:
    result = filter_relevant_hits(hits, 2.0)

    assert result == hits
    assert result is not hits


def test_preserve_original_order() -> None:
    hits = [
        make_hit(0, 0.4),
        make_hit(1, 0.1),
        make_hit(2, 0.8),
        make_hit(3, 0.2),
    ]

    result = filter_relevant_hits(hits, 0.5)

    assert result == [hits[0], hits[1], hits[3]]


def test_original_hits_not_mutated(
    hits: list[SearchHit],
) -> None:
    original = [hit.model_dump() for hit in hits]

    filter_relevant_hits(hits, 0.5)

    assert [hit.model_dump() for hit in hits] == original


@pytest.mark.parametrize(
    ("threshold", "expected_count"),
    [
        (0.0, 1),
        (1.0, 2),
        (2.0, 3),
    ],
)
def test_valid_threshold_boundaries(
    threshold: float,
    expected_count: int,
) -> None:
    hits = [
        make_hit(0, 0.0),
        make_hit(1, 1.0),
        make_hit(2, 2.0),
    ]

    result = filter_relevant_hits(hits, threshold)

    assert len(result) == expected_count


@pytest.mark.parametrize(
    "threshold",
    [
        -0.1,
        2.1,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_threshold_value(
    threshold: float,
) -> None:
    with pytest.raises(ValueError):
        filter_relevant_hits([], threshold)


@pytest.mark.parametrize(
    "threshold",
    [
        True,
        False,
        "0.5",
        None,
        [],
    ],
)
def test_invalid_threshold_type(
    threshold: object,
) -> None:
    with pytest.raises(TypeError):
        filter_relevant_hits(
            [],
            cast(float, threshold),
        )
