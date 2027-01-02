import argparse
from datetime import UTC, datetime
from pathlib import Path

import chromadb

from supportops.bootstrap import build_chat_service
from supportops.config import AppConfig
from supportops.evaluation.answers import collect_dev_answers
from supportops.evaluation.loader import load_evaluation_cases


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect dev answers for manual review")
    parser.add_argument("--top-k", type=int, choices=range(1, 21), default=5)
    parser.add_argument("--max-distance", type=float, default=AppConfig().max_distance)
    parser.add_argument("--live", action="store_true", help="Allow paid API requests")
    args = parser.parse_args()

    config = AppConfig(max_distance=args.max_distance)
    cases = load_evaluation_cases(
        Path("data/evaluation/golden_dataset.jsonl"), Path("data/knowledge_base")
    )
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    output = (
        Path(".supportops/evaluation") / f"dev_k{args.top_k}_d{config.max_distance}_{stamp}.jsonl"
    )
    print(f"Model: {config.llm_model} | Embeddings: {config.embedding_model}")
    print(f"Output: {output}")
    if not args.live:
        print("Dry run: dataset loaded. Pass --live to collect answers.")
        return

    if not config.chroma_path.is_dir():
        raise SystemExit("Missing Chroma directory. Check the index.")
    db = chromadb.PersistentClient(path=str(config.chroma_path))
    try:
        collection = db.get_collection(name=config.collection_name, embedding_function=None)
        if not collection.count():
            raise SystemExit("The Chroma collection is empty.")
    finally:
        close = getattr(db, "close", None)
        if callable(close):
            close()

    with build_chat_service(config) as service:
        count = collect_dev_answers(
            cases, service.run, output, top_k=args.top_k, max_distance=config.max_distance
        )
    print(f"Completed: {count} records")


if __name__ == "__main__":
    main()
