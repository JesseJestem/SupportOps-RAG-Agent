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
    def __init__(self, *steps: AgentStep) -> None:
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


def search(query: str, call_id: str = "call_1") -> AgentToolRequest:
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


def final(answer: str = "Reset your password. [Source 1]") -> AgentFinalAnswer:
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
    provider: FakeAgentProvider, retrieval: Mock, *, max_steps: int = 4, max_tool_calls: int = 3
) -> AgentLoop:
    return AgentLoop(
        agent_provider=provider,
        search_tool=KnowledgeSearchTool(retrieval_service=retrieval),
        context_builder=ContextBuilder(encoding_name="o200k_base"),
        prompt_builder=PromptBuilder(),
        answer_validator=AnswerValidator(),
        max_steps=max_steps,
        max_tool_calls=max_tool_calls,
    )


@pytest.fixture
def retrieval() -> Mock:
    mock = Mock(spec=RetrievalService)
    mock.retrieve.return_value = []
    return mock


def test_final_answer_at_both_limits(retrieval: Mock) -> None:
    retrieval.retrieve.return_value = [make_hit("password.md", "Reset your password.")]
    provider = FakeAgentProvider(search("reset"), final())
    loop = make_loop(provider, retrieval, max_steps=2, max_tool_calls=1)

    decision = loop.run("How do I reset my password?")

    assert decision.answer == "Reset your password. [Source 1]"
    assert decision.sources == ["Source 1: password.md"]
    assert decision.abstention_reason is None


def test_searches_send_only_new_sources(retrieval: Mock) -> None:
    first = make_hit("password.md", "Reset your password.")
    second = make_hit("recovery.md", "Verify your identity.")
    retrieval.retrieve.side_effect = [[first], [second, first]]
    provider = FakeAgentProvider(
        search("reset"),
        search("recovery", "call_2"),
        final("Reset your password [Source 1]. Verify your identity [Source 2]."),
    )

    decision = make_loop(provider, retrieval).run("How do I recover my account?")

    assert decision.sources == ["Source 1: password.md", "Source 2: recovery.md"]
    assert "[Source 1]" in provider.outputs[0].output
    assert "[Source 2]" in provider.outputs[1].output
    assert "[Source 1]" not in provider.outputs[1].output


def test_answer_without_search_abstains(retrieval: Mock) -> None:
    decision = make_loop(FakeAgentProvider(final()), retrieval).run("Password reset?")

    assert decision.abstention_reason == "no_context"
    assert decision.sources == []
    retrieval.retrieve.assert_not_called()


@pytest.mark.parametrize(
    "second_query,max_steps,max_tool_calls,reason",
    [
        ("  reset  ", 4, 3, "repeated_tool_call"),
        ("recovery", 2, 3, "step_limit_reached"),
        ("recovery", 4, 1, "tool_call_limit_reached"),
    ],
    ids=["normalized-repeat", "step-limit", "tool-limit"],
)
def test_stop_before_second_search(
    retrieval: Mock, second_query: str, max_steps: int, max_tool_calls: int, reason: str
) -> None:
    provider = FakeAgentProvider(search("reset"), search(second_query, "call_2"))
    loop = make_loop(provider, retrieval, max_steps=max_steps, max_tool_calls=max_tool_calls)

    decision = loop.run("How do I recover my account?")

    assert decision.abstention_reason == reason
    retrieval.retrieve.assert_called_once()
    assert len(provider.outputs) == 1


def test_retry_after_empty_search(retrieval: Mock) -> None:
    retrieval.retrieve.side_effect = [[], [make_hit("password.md", "Reset your password.")]]
    provider = FakeAgentProvider(search("forgot"), search("reset", "call_2"), final())

    decision = make_loop(provider, retrieval).run("I forgot my password.")

    assert decision.sources == ["Source 1: password.md"]
    assert provider.outputs[0].output.strip()
    assert "[Source 1]" in provider.outputs[1].output


def test_failed_search_stops_loop(retrieval: Mock) -> None:
    retrieval.retrieve.side_effect = RetrievalError("Search unavailable")
    provider = FakeAgentProvider(search("reset"))

    with pytest.raises(ToolExecutionError):
        make_loop(provider, retrieval).run("Password reset?")

    assert provider.outputs == []


def test_runs_do_not_share_state(retrieval: Mock) -> None:
    retrieval.retrieve.side_effect = [
        [make_hit("password.md", "Reset your password.")],
        [make_hit("recovery.md", "Verify your identity.")],
    ]
    provider = FakeAgentProvider(
        search("help"),
        final(),
        search("help", "call_2"),
        final("Verify your identity. [Source 1]"),
    )
    loop = make_loop(provider, retrieval, max_steps=2, max_tool_calls=1)

    first = loop.run("First question")
    second = loop.run("Second question")

    assert first.sources == ["Source 1: password.md"]
    assert second.sources == ["Source 1: recovery.md"]
    assert "Reset your password." not in provider.outputs[1].output
