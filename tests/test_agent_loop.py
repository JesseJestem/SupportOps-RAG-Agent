import json
from unittest.mock import Mock

import pytest

from supportops.agents.loop import AgentLoop
from supportops.agents.models import (
    AgentFinalAnswer,
    AgentStep,
    AgentToolOutput,
    AgentToolRequest,
)
from supportops.answers.validator import AnswerValidator
from supportops.context.builder import ContextBuilder
from supportops.ingestion.models import Chunk
from supportops.llm.models import LLMResult
from supportops.prompts.builder import PromptBuilder
from supportops.prompts.models import PromptResult
from supportops.services.exceptions import RetrievalError
from supportops.services.retrieval import RetrievalService
from supportops.storage.models import SearchHit
from supportops.tools.exceptions import ToolExecutionError
from supportops.tools.knowledge_search import KnowledgeSearchTool
from supportops.tools.models import ToolCall


class FakeAgentProvider:
    def __init__(self, steps: list[AgentStep]) -> None:
        self._steps = iter(steps)
        self.outputs: list[AgentToolOutput] = []

    def start(self, prompt: PromptResult) -> AgentStep:
        return next(self._steps)

    def continue_with_tool_output(
        self,
        request: AgentToolRequest,
        output: AgentToolOutput,
    ) -> AgentStep:
        assert output.call_id == request.call.call_id

        self.outputs.append(output)

        return next(self._steps)


def make_tool_request(query: str, call_id: str) -> AgentToolRequest:
    return AgentToolRequest(
        call=ToolCall(
            call_id=call_id,
            name="search_knowledge_base",
            arguments=json.dumps({"query": query}),
        ),
        continuation="opaque-test-state",
        model="test-model",
        response_id=f"resp_{call_id}",
    )


def make_final_answer(
    answer: str = "Reset your password in settings. [Source 1]",
) -> AgentFinalAnswer:
    return AgentFinalAnswer(
        result=LLMResult(
            answer=answer,
            status="answered",
            model="test-model",
            response_id="resp_final",
        )
    )


def make_hit(source: str, content: str) -> SearchHit:
    return SearchHit(
        chunk=Chunk(
            chunk_id=f"{source}::0",
            document_id=source,
            title="Support article",
            category="account",
            file_type="md",
            source=source,
            content=content,
            chunk_index=0,
            start_char=0,
            end_char=len(content),
        ),
        distance=0.1,
    )


def make_loop(
    provider: FakeAgentProvider,
    retrieval: Mock,
    *,
    max_steps: int = 4,
    max_tool_calls: int = 3,
) -> AgentLoop:
    return AgentLoop(
        agent_provider=provider,
        search_tool=KnowledgeSearchTool(
            retrieval_service=retrieval,
        ),
        context_builder=ContextBuilder(
            encoding_name="o200k_base",
            max_tokens=2000,
        ),
        prompt_builder=PromptBuilder(),
        answer_validator=AnswerValidator(),
        max_steps=max_steps,
        max_tool_calls=max_tool_calls,
    )


@pytest.fixture
def retrieval() -> Mock:
    return Mock(spec=RetrievalService)


def test_search_returns_grounded_answer(retrieval: Mock) -> None:
    retrieval.retrieve.return_value = [
        make_hit("account/password.md", "Reset your password in settings.")
    ]

    provider = FakeAgentProvider(
        [
            make_tool_request("password reset", "call_1"),
            make_final_answer(),
        ]
    )

    loop = make_loop(provider, retrieval)

    decision = loop.run("How do I reset my password?")

    assert decision.answer == "Reset your password in settings. [Source 1]"
    assert decision.sources == ["Source 1: account/password.md"]
    assert decision.abstention_reason is None


def test_multiple_searches_preserve_sources(retrieval: Mock) -> None:
    first = make_hit("account/password.md", "Reset your password.")
    second = make_hit("account/recovery.md", "Verify your identity.")

    retrieval.retrieve.side_effect = [
        [first],
        [first, second],
    ]

    provider = FakeAgentProvider(
        [
            make_tool_request("password reset", "call_1"),
            make_tool_request("account recovery", "call_2"),
            make_final_answer("Reset your password [Source 1]. Verify your identity [Source 2]."),
        ]
    )

    loop = make_loop(provider, retrieval)

    decision = loop.run("How can I recover my account?")

    assert decision.sources == [
        "Source 1: account/password.md",
        "Source 2: account/recovery.md",
    ]

    assert "[Source 2]" in provider.outputs[1].output
    assert "[Source 1]" not in provider.outputs[1].output


def test_final_answer_without_search_abstains(retrieval: Mock) -> None:
    provider = FakeAgentProvider([make_final_answer()])

    loop = make_loop(provider, retrieval)

    decision = loop.run("How do I reset my password?")

    assert decision.abstention_reason == "no_context"
    assert decision.sources == []


def test_repeated_search_stops_before_execution(retrieval: Mock) -> None:
    retrieval.retrieve.return_value = []

    provider = FakeAgentProvider(
        [
            make_tool_request("password reset", "call_1"),
            make_tool_request("  password reset  ", "call_2"),
        ]
    )

    loop = make_loop(provider, retrieval)

    decision = loop.run("How do I reset my password?")

    assert decision.abstention_reason == "repeated_tool_call"
    retrieval.retrieve.assert_called_once()


@pytest.mark.parametrize(
    ("max_steps", "max_tool_calls", "expected_reason"),
    [
        (2, 3, "step_limit_reached"),
        (4, 1, "tool_call_limit_reached"),
    ],
)
def test_execution_limits_stop_additional_searches(
    retrieval: Mock,
    max_steps: int,
    max_tool_calls: int,
    expected_reason: str,
) -> None:
    retrieval.retrieve.return_value = []

    provider = FakeAgentProvider(
        [
            make_tool_request("password reset", "call_1"),
            make_tool_request("account recovery", "call_2"),
        ]
    )

    loop = make_loop(
        provider,
        retrieval,
        max_steps=max_steps,
        max_tool_calls=max_tool_calls,
    )

    decision = loop.run("How can I recover my account?")

    assert decision.abstention_reason == expected_reason
    retrieval.retrieve.assert_called_once()


def test_empty_search_allows_a_different_query(retrieval: Mock) -> None:
    retrieval.retrieve.side_effect = [
        [],
        [
            make_hit(
                "account/password.md",
                "Reset your password in settings.",
            )
        ],
    ]

    provider = FakeAgentProvider(
        [
            make_tool_request("forgot credentials", "call_1"),
            make_tool_request("password reset", "call_2"),
            make_final_answer(),
        ]
    )

    loop = make_loop(provider, retrieval)

    decision = loop.run("I forgot my password.")

    assert decision.abstention_reason is None
    assert decision.sources == ["Source 1: account/password.md"]
    assert provider.outputs[0].output.strip()
    assert "[Source 1]" in provider.outputs[1].output


def test_search_failure_stops_execution(retrieval: Mock) -> None:
    retrieval.retrieve.side_effect = RetrievalError("Search unavailable")

    provider = FakeAgentProvider(
        [
            make_tool_request("password reset", "call_1"),
        ]
    )

    loop = make_loop(provider, retrieval)

    with pytest.raises(ToolExecutionError):
        loop.run("How do I reset my password?")

    assert provider.outputs == []


def test_consecutive_runs_do_not_share_state(retrieval: Mock) -> None:
    retrieval.retrieve.side_effect = [
        [make_hit("account/password.md", "Reset your password.")],
        [make_hit("account/recovery.md", "Verify your identity.")],
    ]

    provider = FakeAgentProvider(
        [
            make_tool_request("account help", "call_1"),
            make_final_answer("Reset your password. [Source 1]"),
            make_tool_request("account help", "call_2"),
            make_final_answer("Verify your identity. [Source 1]"),
        ]
    )

    loop = make_loop(provider, retrieval)

    first = loop.run("First question")
    second = loop.run("Second question")

    assert first.sources == ["Source 1: account/password.md"]
    assert second.sources == ["Source 1: account/recovery.md"]
    assert second.abstention_reason is None
