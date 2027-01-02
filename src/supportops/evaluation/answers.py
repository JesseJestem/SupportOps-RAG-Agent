from collections.abc import Callable
from pathlib import Path
from time import perf_counter

from supportops.evaluation.answer_models import AnswerEvaluationRecord
from supportops.evaluation.models import EvaluationCase
from supportops.schemas import ChatRequest
from supportops.services.chat import ChatRun


def collect_dev_answers(
    cases: list[EvaluationCase],
    run: Callable[[ChatRequest], ChatRun],
    output: Path,
    *,
    top_k: int,
    max_distance: float,
) -> int:
    selected = [
        case
        for case in cases
        if case.split == "dev" and case.expected_behavior in ("answer", "abstention")
    ]

    if not selected:
        raise ValueError("No dev cases for answer evaluation")

    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("x", encoding="utf-8") as file:
        for case in selected:
            request = ChatRequest(message=case.question, top_k=top_k)

            start = perf_counter()
            result = run(request)
            latency_ms = (perf_counter() - start) * 1000

            record = AnswerEvaluationRecord(
                case=case,
                context=result.context,
                decision=result.decision,
                llm_result=result.llm_result,
                top_k=request.top_k,
                max_distance=max_distance,
                latency_ms=latency_ms,
            )

            file.write(record.model_dump_json() + "\n")
            file.flush()

    return len(selected)
