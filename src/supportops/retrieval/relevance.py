import math

from supportops.storage.models import SearchHit


def filter_relevant_hits(
    hits: list[SearchHit],
    max_distance: float,
) -> list[SearchHit]:
    if not isinstance(max_distance, (int, float)) or isinstance(max_distance, bool):
        raise TypeError("max_distance must be a number")

    if not math.isfinite(max_distance) or not 0 <= max_distance <= 2:
        raise ValueError("max_distance must be finite and between 0 and 2")

    relevant_hits = []
    for hit in hits:
        if hit.distance <= max_distance:
            relevant_hits.append(hit)

    return relevant_hits
