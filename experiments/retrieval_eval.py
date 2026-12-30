"""Run from the repository root. Uses paid query embeddings, no generation."""

from contextlib import ExitStack
from pathlib import Path

import chromadb
from openai import OpenAI

from supportops.config import AppConfig
from supportops.embeddings.openai_provider import OpenAIEmbeddingProvider
from supportops.evaluation.loader import load_evaluation_cases
from supportops.evaluation.metrics import score_at_k
from supportops.evaluation.models import EvaluationCase
from supportops.evaluation.retrieval import evaluate_dev_retrieval
from supportops.retrieval.relevance import filter_relevant_hits
from supportops.services.retrieval import RetrievalService
from supportops.storage.chroma_store import ChromaVectorStore
from supportops.storage.models import SearchHit


def print_diagnostics(cases: list[EvaluationCase], rankings: dict[str, list[SearchHit]]) -> None:
    print("\nIncomplete source coverage on dev")
    for case in cases:
        if case.split != "dev" or case.expected_behavior != "answer":
            continue
        hits = rankings[case.question]
        expected = set(case.expected_sources)
        first = filter_relevant_hits(hits[:3], 0.6)
        if expected.issubset(hit.chunk.source for hit in first):
            continue

        print(f"\n{case.id} | {case.question}")
        print("  Expected:", ", ".join(sorted(expected)))
        for k, cutoff in ((3, 0.6), (5, 0.6), (5, 0.7), (10, None)):
            selected = hits[:k]
            if cutoff is not None:
                selected = filter_relevant_hits(selected, cutoff)
            sources = [hit.chunk.source for hit in selected]
            score = score_at_k(case.expected_sources, sources, k)
            missing = ", ".join(sorted(expected.difference(sources))) or "-"
            limit = "off" if cutoff is None else str(cutoff)
            print(
                f"  k={k:2} max_distance={limit} recall={score.recall:.4f} "
                f"rr={score.reciprocal_rank:.4f} missing={missing}"
            )
        for rank, hit in enumerate(hits, start=1):
            mark = "*" if hit.chunk.source in expected else " "
            print(f" {mark}{rank:2} {hit.distance:.6f} {hit.chunk.source} #{hit.chunk.chunk_index}")


def main() -> None:
    config = AppConfig()
    cases = load_evaluation_cases(
        Path("data/evaluation/golden_dataset.jsonl"), Path("data/knowledge_base")
    )
    if not config.chroma_path.is_dir():
        raise SystemExit("Missing Chroma directory. Check the working directory and index.")

    with ExitStack() as stack:
        db = chromadb.PersistentClient(path=str(config.chroma_path))
        close = getattr(db, "close", None)
        if callable(close):
            stack.callback(close)
        collection = db.get_collection(name=config.collection_name, embedding_function=None)
        if not collection.count():
            raise SystemExit("Empty Chroma collection. Check the index before evaluation.")

        client = stack.enter_context(OpenAI(timeout=config.timeout, max_retries=config.max_retries))
        provider = OpenAIEmbeddingProvider(client=client)
        if provider.model != config.embedding_model:
            raise ValueError("Embedding model mismatch")
        store = ChromaVectorStore(
            client=db,
            embedding_model=provider.model,
            dimensions=provider.dimensions,
            collection_name=config.collection_name,
        )
        service = RetrievalService(provider=provider, store=store)
        rankings: dict[str, list[SearchHit]] = {}

        def retrieve_and_record(question: str, k: int) -> list[SearchHit]:
            hits = service.retrieve(question, k)
            rankings[question] = hits
            return hits

        results = evaluate_dev_retrieval(cases, retrieve_and_record)

    print(f"Split: dev | Queries: {results[0].queries} | Embeddings: {provider.model}")
    print(" K  MaxDistance   Recall@K    MRR@K  AvgChunks")
    for row in results:
        cutoff = "off" if row.max_distance is None else f"{row.max_distance:.1f}"
        print(
            f"{row.k:2}  {cutoff:>11}   {row.mean_recall:8.4f}  "
            f"{row.mrr:7.4f}  {row.avg_chunks:9.2f}"
        )

    print_diagnostics(cases, rankings)


if __name__ == "__main__":
    main()
