from supportops.embeddings.exceptions import EmbeddingError
from supportops.embeddings.provider import EmbeddingProvider
from supportops.services.exceptions import RetrievalError
from supportops.storage.models import SearchHit
from supportops.storage.protocols import VectorSearchStore


class RetrievalService:
    def __init__(
        self,
        provider: EmbeddingProvider,
        store: VectorSearchStore,
    ) -> None:
        if provider.model != store.embedding_model:
            raise ValueError("Incompatible embedding model")

        if provider.dimensions != store.dimensions:
            raise ValueError("Incompatible dimensions")

        self._provider = provider
        self._store = store

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        category: str | None = None,
    ) -> list[SearchHit]:
        if not isinstance(query, str):
            raise ValueError("Query must be a string")  # noqa: TRY004

        normalized_query = query.strip()
        if not 1 <= len(normalized_query) <= 2000:
            raise ValueError("Query must be between 1 and 2000 characters")

        if not isinstance(top_k, int) or isinstance(top_k, bool):
            raise ValueError("Top k must be an integer")  # noqa: TRY004

        if not 1 <= top_k <= 20:
            raise ValueError("Top k must be between 1 and 20")

        if category is not None:
            if not isinstance(category, str):
                raise ValueError("Category must be a string")

            category = category.strip()

            if not category:
                raise ValueError("Category must not be empty")

        try:
            embedding = self._provider.embed_text(normalized_query)
        except EmbeddingError as exc:
            raise RetrievalError("Query embedding generation failed") from exc

        try:
            hits = self._store.query(
                embedding=embedding,
                top_k=top_k,
                category=category,
            )

        except Exception as exc:
            raise RetrievalError("Vector search failed") from exc

        return hits
