from pathlib import Path

import pytest

from supportops.answers.validator import AnswerValidator
from supportops.context.models import ContextResult
from supportops.evaluation.answer_models import AnswerEvaluationRecord
from supportops.evaluation.answers import collect_dev_answers
from supportops.evaluation.models import EvaluationCase
from supportops.schemas import ChatRequest
from supportops.services.chat import ChatRun


def no_context(request: ChatRequest) -> ChatRun:
    return ChatRun(
        context=ContextResult(text="", selected_hits=[], token_count=0),
        decision=AnswerValidator.abstain("no_context"),
        llm_result=None,
    )


def test_collects_only_dev_questions_and_keeps_wrong_decisions(tmp_path: Path) -> None:
    answer = EvaluationCase(
        id="a",
        split="dev",
        question="Price?",
        expected_behavior="answer",
        expected_sources=["price.md"],
        required_facts=["USD 49"],
    )
    cases = [
        answer,
        EvaluationCase(id="b", split="dev", question="SLA?", expected_behavior="abstention"),
        answer.model_copy(update={"id": "c", "split": "test", "question": "Refund?"}),
        EvaluationCase(
            id="d",
            split="dev",
            question="Open a ticket?",
            expected_behavior="pending_action",
            expected_tool="create_support_ticket",
        ),
    ]
    calls: list[str] = []

    def run(request: ChatRequest) -> ChatRun:
        calls.append(request.message)
        return no_context(request)

    output = tmp_path / "answers.jsonl"
    collect_dev_answers(cases, run, output, top_k=3, max_distance=0.6)

    records = [
        AnswerEvaluationRecord.model_validate_json(line)
        for line in output.read_text(encoding="utf-8").splitlines()
    ]
    assert calls == ["Price?", "SLA?"]
    assert [row.case.id for row in records] == ["a", "b"]
    assert records[0].decision.abstention_reason == "no_context"


def test_failed_request_leaves_only_completed_records(tmp_path: Path) -> None:
    cases = [
        EvaluationCase(id=q, split="dev", question=q, expected_behavior="abstention")
        for q in ("first", "second")
    ]

    def run(request: ChatRequest) -> ChatRun:
        if request.message == "second":
            raise RuntimeError("provider unavailable")
        return no_context(request)

    output = tmp_path / "partial.jsonl"
    with pytest.raises(RuntimeError):
        collect_dev_answers(cases, run, output, top_k=5, max_distance=0.6)

    saved = AnswerEvaluationRecord.model_validate_json(output.read_text(encoding="utf-8"))
    assert saved.case.id == "first"
