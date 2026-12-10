import math

from openai import APIError, OpenAI
from openai.types import CreateEmbeddingResponse

from supportops.embeddings.exceptions import (
    EmbeddingRequestError,
    EmbeddingResponseError,
)
from supportops.ingestion.tokenizer import count_tokens


class OpenAIEmbeddingProvider:
    _MODEL = "text-embedding-3-small"
    _DIMENSIONS = 1536
    _MAX_INPUT_TOKENS = 8191
    _MAX_BATCH_SIZE = 32

    def __init__(
        self,
        client: OpenAI,
        batch_size: int = 32,
    ) -> None:
        if not 1 <= batch_size <= self._MAX_BATCH_SIZE:
            raise ValueError("Batch size must be between 1 and 32")

        self._client = client
        self._batch_size = batch_size

    @property
    def model(self) -> str:
        return self._MODEL

    @property
    def dimensions(self) -> int:
        return self._DIMENSIONS

    def _validate_texts(self, texts: list[str]) -> None:
        for index, text in enumerate(texts):
            if not text.strip():
                raise ValueError(f"Text at index {index} cannot be empty")

            token_count = count_tokens(
                text,
                model=self.model,
            )

            if token_count > self._MAX_INPUT_TOKENS:
                raise ValueError(f"Text at index {index} exceeds token limit")

    def embed_text(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]

    def embed_texts(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        self._validate_texts(texts)

        if not texts:
            return []

        embeddings: list[list[float]] = []

        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            embeddings.extend(self._embed_batch(batch))

        return embeddings

    def _validate_response(
        self,
        response: CreateEmbeddingResponse,
        expected_count: int,
    ) -> list[list[float]]:
        if len(response.data) != expected_count:
            raise EmbeddingResponseError("Unexpected number of embeddings")

        vectors_by_index: dict[int, list[float]] = {}

        for item in response.data:
            index = item.index
            vector = item.embedding

            if not 0 <= index < expected_count:
                raise EmbeddingResponseError("Embedding index out of range")

            if index in vectors_by_index:
                raise EmbeddingResponseError("Duplicate embedding index")

            if len(vector) != self.dimensions:
                raise EmbeddingResponseError("Unexpected embedding dimensions")

            if not all(math.isfinite(value) for value in vector):
                raise EmbeddingResponseError("Unexpected embedding values")

            vectors_by_index[index] = vector

        return [vectors_by_index[index] for index in range(expected_count)]

    def _embed_batch(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        try:
            response = self._client.embeddings.create(
                model=self.model,
                input=texts,
                encoding_format="float",
            )

        except APIError as exc:
            raise EmbeddingRequestError("Embedding API request failed") from exc

        return self._validate_response(
            response,
            expected_count=len(texts),
        )
