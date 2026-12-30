import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from supportops.evaluation.loader import load_evaluation_cases
from supportops.evaluation.models import EvaluationCase


@pytest.fixture
def kb(tmp_path: Path) -> Path:
    root = tmp_path / "knowledge_base"
    (root / "account").mkdir(parents=True)
    (root / "account/reset.md").write_text("Links expire after 30 minutes.", encoding="utf-8")
    return root


def answer_case(**changes: object) -> dict[str, object]:
    return {
        "id": "reset_01",
        "split": "dev",
        "question": "When does the reset link expire?",
        "expected_behavior": "answer",
        "expected_sources": ["account/reset.md"],
        "required_facts": ["The link expires after 30 minutes."],
        **changes,
    }


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param({"expected_sources": []}, id="answer-without-evidence"),
        pytest.param({"required_facts": []}, id="answer-without-facts"),
        pytest.param({"expected_behavior": "abstention"}, id="abstention-with-answer-facts"),
        pytest.param(
            {"expected_behavior": "pending_action", "expected_sources": []},
            id="action-without-tool",
        ),
        pytest.param(
            {"expected_behavior": "pending_action", "expected_tool": "create_support_ticket"},
            id="direct-action-with-sources",
        ),
    ],
)
def test_rejects_inconsistent_expectations(changes: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        EvaluationCase.model_validate(answer_case(**changes))


def test_rejects_duplicate_id_across_splits(tmp_path: Path, kb: Path) -> None:
    path = tmp_path / "cases.jsonl"
    first = json.dumps(answer_case())
    second = json.dumps(answer_case(split="test", question="How long is a link valid?"))
    path.write_text(f"{first}\n{second}\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"Duplicate.*line 2.*reset_01"):
        load_evaluation_cases(path, kb)


def test_rejects_one_unknown_source_among_valid_sources(tmp_path: Path, kb: Path) -> None:
    path = tmp_path / "cases.jsonl"
    row = answer_case(expected_sources=["account/reset.md", "account/missing.md"])
    path.write_text(json.dumps(row), encoding="utf-8")

    with pytest.raises(ValueError, match=r"line 1.*account/missing\.md"):
        load_evaluation_cases(path, kb)


def test_reports_physical_line_of_invalid_json(tmp_path: Path, kb: Path) -> None:
    path = tmp_path / "cases.jsonl"
    path.write_text(json.dumps(answer_case()) + "\n\n{broken", encoding="utf-8")

    with pytest.raises(ValueError, match=r"Invalid evaluation case at line 3"):
        load_evaluation_cases(path, kb)


def test_rejects_dataset_without_cases(tmp_path: Path, kb: Path) -> None:
    path = tmp_path / "cases.jsonl"
    path.write_text("\n   \n", encoding="utf-8")

    with pytest.raises(ValueError, match="empty"):
        load_evaluation_cases(path, kb)


def test_golden_dataset_has_disjoint_question_splits() -> None:
    data = Path(__file__).resolve().parents[1] / "data"
    cases = load_evaluation_cases(data / "evaluation/golden_dataset.jsonl", data / "knowledge_base")

    questions: dict[str, set[str]] = {"dev": set(), "test": set()}
    for case in cases:
        questions[case.split].add(" ".join(case.question.casefold().split()))

    assert questions["dev"] and questions["test"]
    assert questions["dev"].isdisjoint(questions["test"])
