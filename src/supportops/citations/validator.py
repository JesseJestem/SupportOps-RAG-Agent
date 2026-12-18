import re

from supportops.context.models import ContextResult


class CitationValidationError(ValueError):
    """Raised when an answer contains an invalid citation."""


_CITATION_START = re.compile(r"\[\s*source(?=\b|[\d_])", re.IGNORECASE)
_VALID_CITATION = re.compile(r"\[Source ([1-9][0-9]*)\]")


class CitationValidator:
    def validate(
        self,
        answer: str,
        context: ContextResult,
    ) -> list[str]:
        source_map = {
            str(number): hit.chunk.source
            for number, hit in enumerate(context.selected_hits, start=1)
        }

        seen: set[str] = set()
        sources: list[str] = []

        for marker in _CITATION_START.finditer(answer):
            match = _VALID_CITATION.match(answer, marker.start())

            if match is None:
                raise CitationValidationError("Invalid citation format")

            number = match.group(1)
            if number not in source_map:
                raise CitationValidationError("Citation references an unknown source")

            if number in seen:
                continue

            seen.add(number)
            sources.append(f"Source {number}: {source_map[number]}")

        return sources
