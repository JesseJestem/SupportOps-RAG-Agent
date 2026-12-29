from pathlib import Path

from pydantic import ValidationError

from supportops.evaluation.models import EvaluationCase
from supportops.ingestion.loader import load_documents


def load_evaluation_cases(
    path: Path,
    knowledge_base_root: Path,
) -> list[EvaluationCase]:
    available_sources = {document.source for document in load_documents(knowledge_base_root)}

    cases: list[EvaluationCase] = []
    seen_ids: set[str] = set()

    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                case = EvaluationCase.model_validate_json(line)
            except ValidationError as exc:
                raise ValueError(f"Invalid evaluation case at line {line_number}: {exc}") from exc

            if case.id in seen_ids:
                raise ValueError(f"Duplicate evaluation case ID at line {line_number}: {case.id}")

            missing_sources = set(case.expected_sources) - available_sources

            if missing_sources:
                raise ValueError(
                    f"Unknown sources at line {line_number}: {sorted(missing_sources)}"
                )

            seen_ids.add(case.id)
            cases.append(case)

    if not cases:
        raise ValueError("Evaluation dataset is empty")

    return cases
