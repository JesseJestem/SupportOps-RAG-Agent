from pathlib import Path

from supportops.embeddings.provider import EmbeddingProvider
from supportops.ingestion.chunker import chunk_document_by_tokens
from supportops.ingestion.exceptions import IngestionError
from supportops.ingestion.loader import load_documents
from supportops.ingestion.models import IngestionConfig, IngestionResult
from supportops.ingestion.normalizer import normalize_document
from supportops.storage.chroma_store import ChromaVectorStore


class IngestionPipeline:
    def __init__(
        self,
        provider: EmbeddingProvider,
        store: ChromaVectorStore,
        config: IngestionConfig,
    ) -> None:
        if provider.model != store.embedding_model:
            raise ValueError("Incompatible embedding model")

        if provider.dimensions != store.dimensions:
            raise ValueError("Incompatible embedding dimensions")

        self._provider = provider
        self._store = store
        self._config = config

    def ingest(
        self,
        root_dir: Path,
    ) -> IngestionResult:
        documents = load_documents(root_dir)

        document_ids = [document.document_id for document in documents]

        if len(set(document_ids)) != len(document_ids):
            raise ValueError("Duplicate document IDs")

        documents_processed = 0
        chunks_upserted = 0
        stale_chunks_deleted = 0

        for document in documents:
            document_id = document.document_id

            try:
                normalized = normalize_document(document)
            except Exception as exc:
                raise IngestionError(f"Normalization failed for {document_id}") from exc

            try:
                chunks = chunk_document_by_tokens(
                    normalized,
                    max_tokens=self._config.max_tokens,
                    chunk_size=self._config.chunk_size,
                    chunk_overlap=self._config.chunk_overlap,
                    model=self._provider.model,
                )
            except Exception as exc:
                raise IngestionError(f"Chunking failed for {document_id}") from exc

            texts = [chunk.content for chunk in chunks]

            try:
                embeddings = self._provider.embed_texts(texts)
            except Exception as exc:
                raise IngestionError(f"Embedding generation failed for {document_id}") from exc

            try:
                existing_ids = self._store.get_chunk_ids(document_id)
            except Exception as exc:
                raise IngestionError(f"Chunk ID lookup failed for {document_id}") from exc

            new_ids = {chunk.chunk_id for chunk in chunks}

            stale_ids = sorted(set(existing_ids) - new_ids)

            try:
                self._store.upsert(
                    chunks=chunks,
                    embeddings=embeddings,
                )
            except Exception as exc:
                raise IngestionError(f"Upsert failed for {document_id}") from exc

            if stale_ids:
                try:
                    self._store.delete_chunks(stale_ids)
                except Exception as exc:
                    raise IngestionError(f"Deletion failed for {document_id}") from exc

            documents_processed += 1
            chunks_upserted += len(chunks)
            stale_chunks_deleted += len(stale_ids)

        return IngestionResult(
            documents_processed=documents_processed,
            chunks_upserted=chunks_upserted,
            stale_chunks_deleted=stale_chunks_deleted,
            total_chunks=self._store.count(),
        )
