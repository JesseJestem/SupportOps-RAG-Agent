import argparse
from pathlib import Path
from statistics import fmean, median

from pydantic import BaseModel, ValidationError

from supportops.evaluation.answer_metrics import (
    calculate_abstention_metrics,
    calculate_answer_quality,
)
from supportops.evaluation.answer_models import AnswerEvaluationRecord, AnswerReview
from supportops.evaluation.loader import load_evaluation_cases


def read_jsonl[T: BaseModel](path: Path, model: type[T]) -> list[T]:
    rows: list[T] = []
    with path.open(encoding="utf-8-sig") as file:
        for number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                rows.append(model.model_validate_json(line))
            except ValidationError as exc:
                raise ValueError(f"{path}, line {number}: {exc}") from exc
    return rows


def validate_dev_run(records: list[AnswerEvaluationRecord]) -> None:
    cases = load_evaluation_cases(
        Path("data/evaluation/golden_dataset.jsonl"), Path("data/knowledge_base")
    )
    expected = {
        case.id: case
        for case in cases
        if case.split == "dev" and case.expected_behavior in ("answer", "abstention")
    }
    actual = {record.case.id: record.case for record in records}
    if not records or len(actual) != len(records):
        raise ValueError("Empty run or duplicate case IDs")
    if actual != expected:
        missing = sorted(expected.keys() - actual.keys())
        extra = sorted(actual.keys() - expected.keys())
        changed = sorted(
            key for key in actual.keys() & expected.keys() if actual[key] != expected[key]
        )
        raise ValueError(
            f"Dev dataset mismatch: missing={missing}, extra={extra}, changed={changed}"
        )
    if len({(r.top_k, r.max_distance) for r in records}) != 1:
        raise ValueError("Mixed retrieval settings")
    if len({r.llm_result.model for r in records if r.llm_result is not None}) > 1:
        raise ValueError("Mixed generation models")


def percent(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.2%}"


def print_report(path: Path) -> None:
    records = read_jsonl(path, AnswerEvaluationRecord)
    validate_dev_run(records)
    reviews = read_jsonl(path.with_suffix(".reviews.jsonl"), AnswerReview)
    quality = calculate_answer_quality(records, reviews)
    decisions = calculate_abstention_metrics(records)

    first = records[0]
    results = [r.llm_result for r in records if r.llm_result is not None]
    model = results[0].model if results else "N/A"
    latency = [r.latency_ms for r in records]
    usage = [result.usage for result in results if result.usage is not None]

    print(f"Run: {path.name}")
    print(f"Split: dev | Model: {model} | K: {first.top_k} | Max distance: {first.max_distance}")
    print(f"Queries: {decisions.total_queries} | Reviewed answers: {quality.reviewed_answers}")
    print("\nAnswer quality")
    print(f"Required fact coverage: {percent(quality.required_fact_coverage)}")
    print(f"Factual correctness: {percent(quality.factual_correctness)}")
    print(f"Groundedness: {percent(quality.groundedness)}")
    print(f"Citation accuracy: {percent(quality.citation_accuracy)}")
    print(f"Citation coverage: {percent(quality.citation_coverage)}")

    print("\nDecisions")
    print(f"Decision accuracy: {percent(decisions.decision_accuracy)}")
    print(f"Correct abstention rate: {percent(decisions.correct_abstention_rate)}")
    print(f"False abstention rate: {percent(decisions.false_abstention_rate)}")
    print(f"Missed abstentions: {decisions.missed_abstentions}")
    for record in records:
        expected_refusal = record.case.expected_behavior == "abstention"
        reason = record.decision.abstention_reason
        if expected_refusal != (reason is not None):
            print(
                f"{record.case.id}: expected {record.case.expected_behavior}, "
                f"got {reason or 'answer'}"
            )

    print("\nPerformance")
    print(f"Mean latency: {fmean(latency):.0f} ms | Median latency: {median(latency):.0f} ms")
    print(f"LLM results: {len(results)} | Usage available: {len(usage)}/{len(results)}")
    if len(usage) == len(results):
        print(f"Generation tokens (input + output): {sum(item.total_tokens for item in usage)}")
    else:
        print("Generation tokens (input + output): N/A")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Path to the original run JSONL")
    args = parser.parse_args()
    try:
        print_report(args.run)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
