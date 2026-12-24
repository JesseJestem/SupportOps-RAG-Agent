from tiktoken import get_encoding

from supportops.context.models import ContextResult
from supportops.storage.models import SearchHit


class ContextBuilder:
    def __init__(
        self,
        encoding_name: str,
        max_tokens: int = 2000,
    ) -> None:
        if not isinstance(encoding_name, str):
            raise TypeError("encoding_name must be a string")

        normalized_encoding_name = encoding_name.strip()
        if normalized_encoding_name == "":
            raise ValueError("encoding_name must not be empty")

        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool):
            raise TypeError("max_tokens must be an integer")
        if max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer")

        try:
            self._encoding = get_encoding(normalized_encoding_name)
        except ValueError as exc:
            raise ValueError(f"Unknown context encoding: {normalized_encoding_name}") from exc

        self._max_tokens = max_tokens

    def build(
        self,
        hits: list[SearchHit],
    ) -> ContextResult:
        selected_hits: list[SearchHit] = []
        blocks: list[str] = []
        seen_chunk_ids: set[str] = set()
        token_count = 0

        for hit in hits:
            chunk_id = hit.chunk.chunk_id

            if chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(chunk_id)

            source_number = len(selected_hits) + 1

            block = self._format_hit(
                hit=hit,
                source_number=source_number,
            )

            candidate_text = "\n\n".join([*blocks, block])

            candidate_token_count = len(self._encoding.encode_ordinary(candidate_text))

            if candidate_token_count > self._max_tokens:
                continue

            blocks.append(block)
            selected_hits.append(hit)
            token_count = candidate_token_count

        return ContextResult(
            text="\n\n".join(blocks),
            selected_hits=selected_hits,
            token_count=token_count,
        )

    def extend(
        self,
        context: ContextResult,
        hits: list[SearchHit],
    ) -> ContextResult:
        if not isinstance(context, ContextResult):
            raise TypeError("context must be a ContextResult")

        combined_hits = [*context.selected_hits, *hits]

        updated_context = self.build(hits=combined_hits)

        previous_count = len(context.selected_hits)

        if updated_context.selected_hits[:previous_count] != context.selected_hits:
            raise ValueError("Previously selected hits must be preserved")
        if not updated_context.text.startswith(context.text):
            raise ValueError("Previous context text must be preserved")

        return updated_context

    @staticmethod
    def get_added_text(
        previous: ContextResult,
        updated: ContextResult,
    ) -> str:
        if not updated.text.startswith(previous.text):
            raise ValueError("Previous context text must be preserved")

        return updated.text[len(previous.text) :].removeprefix("\n\n")

    def _format_hit(
        self,
        hit: SearchHit,
        source_number: int,
    ) -> str:
        chunk = hit.chunk

        return (
            f"[Source {source_number}]\n"
            f"Title: {chunk.title}\n"
            f"Source: {chunk.source}\n"
            f"Chunk ID: {chunk.chunk_id}\n"
            f"Content:\n{chunk.content}"
        )
