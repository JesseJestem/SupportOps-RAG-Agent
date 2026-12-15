from typing import Protocol

from supportops.storage.models import SearchHit


class VectorSearchStore(Protocol):
    @property
    def embedding_model(self) -> str: ...

    @property
    def dimensions(self) -> int: ...

    def query(
        self,
        embedding: list[float],
        top_k: int = 5,
        category: str | None = None,
    ) -> list[SearchHit]: ...
