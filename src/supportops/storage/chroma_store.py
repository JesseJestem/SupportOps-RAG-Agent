import math
from collections.abc import Sequence

from chromadb.api import ClientAPI
from chromadb.api.types import Metadata, Where

from supportops.ingestion.models import Chunk
from supportops.storage.models import SearchHit


class ChromaVectorStore:
    def __init__(
        self,
        client: ClientAPI,
        embedding_model: str,
        dimensions: int,
        collection_name: str = "supportops_knowledge_base",
    ) -> None:
        if not isinstance(dimensions, int) or isinstance(dimensions, bool) or dimensions <= 0:
            raise ValueError("Dimensions must be a positive integer")

        if not isinstance(embedding_model, str) or not embedding_model.strip():
            raise ValueError("Embedding model must not be empty")

        self._max_batch_size = client.get_max_batch_size()

        if self._max_batch_size <= 0:
            raise ValueError("Max batch size must be positive")

        self._embedding_model = embedding_model
        self._dimensions = dimensions

        self._collection = client.get_or_create_collection(
            name=collection_name,
            embedding_function=None,
            metadata={
                "embedding_model": embedding_model,
                "dimensions": dimensions,
            },
            configuration={
                "hnsw": {"space": "cosine"},
            },
        )

        metadata = self._collection.metadata
        configuration = self._collection.configuration

        if metadata is None:
            raise ValueError("Collection metadata is missing")

        if metadata.get("embedding_model") != self._embedding_model:
            raise ValueError("Incompatible embedding model")

        stored_dimensions = metadata.get("dimensions")

        if (
            not isinstance(stored_dimensions, int)
            or isinstance(stored_dimensions, bool)
            or stored_dimensions != self._dimensions
        ):
            raise ValueError("Incompatible embedding dimensions")

        hnsw = configuration.get("hnsw")

        if hnsw is None or hnsw.get("space") != "cosine":
            raise ValueError("Incompatible distance metric")

    def count(self) -> int:
        return self._collection.count()

    def _validate_embedding(
        self,
        embedding: list[float],
    ) -> None:
        if len(embedding) != self._dimensions:
            raise ValueError("Incompatible embedding dimensions")

        if not all(math.isfinite(value) for value in embedding):
            raise ValueError("Embedding contains non-finite values")

        if not any(value != 0.0 for value in embedding):
            raise ValueError("Zero embedding is not allowed")

    def _chunk_to_metadata(
        self,
        chunk: Chunk,
    ) -> Metadata:
        return {
            "document_id": chunk.document_id,
            "title": chunk.title,
            "source": chunk.source,
            "category": chunk.category,
            "file_type": chunk.file_type,
            "chunk_index": chunk.chunk_index,
            "start_char": chunk.start_char,
            "end_char": chunk.end_char,
        }

    def upsert(
        self,
        chunks: list[Chunk],
        embeddings: list[list[float]],
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings count must match")

        if not chunks:
            return

        ids = [chunk.chunk_id for chunk in chunks]

        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate chunk IDs")

        for embedding in embeddings:
            self._validate_embedding(embedding)

        documents = [chunk.content for chunk in chunks]

        metadatas = [self._chunk_to_metadata(chunk) for chunk in chunks]

        chroma_embeddings: list[Sequence[float] | Sequence[int]] = list(embeddings)

        for start in range(0, len(ids), self._max_batch_size):
            end = start + self._max_batch_size

            self._collection.upsert(
                ids=ids[start:end],
                documents=documents[start:end],
                embeddings=chroma_embeddings[start:end],
                metadatas=metadatas[start:end],
            )

    def query(
        self,
        embedding: list[float],
        top_k: int = 5,
        category: str | None = None,
    ) -> list[SearchHit]:
        self._validate_embedding(embedding)

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        total = self.count()

        if total == 0:
            return []

        n_results = min(total, top_k)

        where: Where | None = None

        if category is not None:
            where = {"category": category}

        query_embeddings: list[Sequence[float] | Sequence[int]] = [embedding]

        result = self._collection.query(
            query_embeddings=query_embeddings,
            n_results=n_results,
            where=where,
            include=[
                "documents",
                "metadatas",
                "distances",
            ],
        )

        documents = result["documents"]
        metadatas = result["metadatas"]
        distances = result["distances"]

        if documents is None or metadatas is None or distances is None:
            raise ValueError("Incomplete query response")

        if (
            len(result["ids"]) != 1
            or len(documents) != 1
            or len(metadatas) != 1
            or len(distances) != 1
        ):
            raise ValueError("Incomplete query response")

        ids = result["ids"][0]
        texts = documents[0]
        metadata_items = metadatas[0]
        distance_values = distances[0]

        hits: list[SearchHit] = []
        for chunk_id, content, metadata, distance in zip(
            ids,
            texts,
            metadata_items,
            distance_values,
            strict=True,
        ):
            if content is None or metadata is None:
                raise ValueError("Incomplete chunk data")

            chunk = Chunk.model_validate(
                {
                    **metadata,
                    "chunk_id": chunk_id,
                    "content": content,
                }
            )

            hit = SearchHit(
                chunk=chunk,
                distance=distance,
            )

            hits.append(hit)

        return hits

    def get_chunk_ids(
        self,
        document_id: str,
    ) -> list[str]:
        result = self._collection.get(
            where={"document_id": document_id},
            include=[],
        )

        return result["ids"]

    def delete_chunks(
        self,
        chunk_ids: list[str],
    ) -> None:
        if not chunk_ids:
            return

        for start in range(0, len(chunk_ids), self._max_batch_size):
            end = start + self._max_batch_size

            self._collection.delete(ids=chunk_ids[start:end])

    @property
    def embedding_model(self) -> str:
        return self._embedding_model

    @property
    def dimensions(self) -> int:
        return self._dimensions
