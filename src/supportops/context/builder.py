from supportops.context.models import ContextResult
from supportops.ingestion.tokenizer import count_tokens, get_encoding
from supportops.storage.models import SearchHit


class ContextBuilder:
    def __init__(
        self,
        model: str,
        max_tokens: int = 2000,
    ) -> None:
        if not isinstance(model, str):
            raise TypeError("Model must be a string")

        normalized_model = model.strip()
        if normalized_model == "":
            raise ValueError("Model must not be empty")

        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool):
            raise TypeError("max_tokens must be an integer")
        if max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer")

        try:
            get_encoding(model=normalized_model)
        except KeyError as exc:
            raise ValueError("Unsupported tokenizer model") from exc

        self._model = normalized_model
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

            candidate_token_count = count_tokens(
                candidate_text,
                model=self._model,
            )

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
