import argparse
import sys
from pathlib import Path

import chromadb
from openai import OpenAI

from supportops.embeddings.openai_provider import OpenAIEmbeddingProvider
from supportops.ingestion.exceptions import IngestionError
from supportops.ingestion.models import IngestionConfig
from supportops.ingestion.pipeline import IngestionPipeline
from supportops.storage.chroma_store import ChromaVectorStore


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Index SupportOps knowledge base")

    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/knowledge_base"),
    )

    parser.add_argument(
        "--db-path",
        type=Path,
        default=Path(".chroma"),
    )

    parser.add_argument(
        "--collection",
        type=str,
        default="supportops_knowledge_base",
    )

    parser.add_argument(
        "--max-tokens",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=1000,
    )

    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )

    args = parser.parse_args(argv)

    try:
        config = IngestionConfig(
            max_tokens=args.max_tokens,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
        )

        if not 1 <= args.batch_size <= 32:
            raise ValueError("Batch size must be between 1 and 32")

    except ValueError:
        parser.error("Invalid ingestion configuration")

    try:
        with OpenAI(
            timeout=30.0,
            max_retries=2,
        ) as client:
            provider = OpenAIEmbeddingProvider(
                client=client,
                batch_size=args.batch_size,
            )

            chroma_client = chromadb.PersistentClient(
                path=str(args.db_path),
            )

            store = ChromaVectorStore(
                client=chroma_client,
                embedding_model=provider.model,
                dimensions=provider.dimensions,
                collection_name=args.collection,
            )

            pipeline = IngestionPipeline(
                provider=provider,
                store=store,
                config=config,
            )

            print("Starting document ingestion...")
            print(f"Model: {provider.model}")
            print(f"Dimensions: {provider.dimensions}")
            print(f"Collection: {args.collection}")

            result = pipeline.ingest(args.root)

    except IngestionError as exc:
        print(f"Ingestion failed: {exc}", file=sys.stderr)
        return 1

    except Exception as exc:  # noqa: BLE001
        print(
            f"Ingestion failed: {type(exc).__name__}",
            file=sys.stderr,
        )

        return 1

    print("\nIngestion completed successfully.\n")

    print(f"Documents processed: {result.documents_processed}")
    print(f"Chunks upserted: {result.chunks_upserted}")
    print(f"Stale chunks deleted: {result.stale_chunks_deleted}")
    print(f"Total indexed chunks: {result.total_chunks}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
