from supportops.evaluation.models import EvaluationCase
from supportops.evaluation.retrieval import evaluate_dev_retrieval
from supportops.storage.models import SearchHit
from tests.factories import make_hit


def test_only_answerable_dev_questions_are_searched_once() -> None:
    case = EvaluationCase(
        id="dev1",
        split="dev",
        question="Price?",
        expected_behavior="answer",
        expected_sources=["price.md"],
        required_facts=["USD 49"],
    )
    cases = [
        case,
        case.model_copy(update={"id": "test1", "split": "test", "question": "Refund?"}),
        EvaluationCase(id="dev2", split="dev", question="SLA?", expected_behavior="abstention"),
        EvaluationCase(
            id="dev3",
            split="dev",
            question="Open a ticket?",
            expected_behavior="pending_action",
            expected_tool="create_support_ticket",
        ),
    ]
    queries: list[str] = []

    def retrieve(question: str, k: int) -> list[SearchHit]:
        queries.append(question)
        return []

    evaluate_dev_retrieval(cases, retrieve)
    assert queries == ["Price?"]


def test_filtered_misses_stay_in_the_average_without_changing_other_settings() -> None:
    cases = [
        EvaluationCase(
            id=source,
            split="dev",
            question=source,
            expected_behavior="answer",
            expected_sources=[source],
            required_facts=["Example fact"],
        )
        for source in ("a.md", "b.md")
    ]

    def retrieve(question: str, k: int) -> list[SearchHit]:
        distance = 0.55 if question == "a.md" else 0.75
        return [make_hit(source=question, distance=distance)]

    rows = {(r.k, r.max_distance): r for r in evaluate_dev_retrieval(cases, retrieve)}
    baseline = rows[5, 0.6]
    assert (baseline.mean_recall, baseline.mrr, baseline.avg_chunks) == (0.5, 0.5, 0.5)
    assert rows[5, None].mean_recall == 1.0
