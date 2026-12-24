import json
from typing import cast
from unittest.mock import Mock

import pytest

from supportops.answers.validator import ABSTENTION_MESSAGE, AnswerValidator
from supportops.context.builder import ContextBuilder
from supportops.ingestion.models import Chunk
from supportops.llm.exceptions import (
    LLMIncompleteResponseError,
    LLMRefusalError,
    LLMRequestError,
    LLMResponseError,
)
from supportops.llm.models import LLMResult, LLMStatus
from supportops.llm.provider import LLMProvider
from supportops.prompts.builder import PromptBuilder
from supportops.schemas import ChatRequest, ChatResponse
from supportops.services.chat import ChatService
from supportops.services.exceptions import RetrievalError
from supportops.services.retrieval import RetrievalService
from supportops.storage.models import SearchHit


def make_hit(source: str, distance: float = 0.1) -> SearchHit:
    content = f"Content of {source}"

    return SearchHit(
        chunk=Chunk(
            chunk_id=f"{source}::0",
            document_id=source,
            title=source,
            source=source,
            category="general",
            file_type="md",
            content=content,
            chunk_index=0,
            start_char=0,
            end_char=len(content),
        ),
        distance=distance,
    )


def make_result(
    answer: str = "Reset your password. [Source 1]",
    status: LLMStatus = "answered",
) -> LLMResult:
    return LLMResult(
        answer=answer,
        status=status,
        model="test-model",
        response_id="resp_test",
    )


class FakeEncoding:
    def encode_ordinary(self, text: str) -> list[int]:
        return list(range(len(text)))


@pytest.fixture(autouse=True)
def offline_tokenizer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "supportops.context.builder.get_encoding",
        Mock(return_value=FakeEncoding()),
    )


@pytest.fixture
def retrieval() -> Mock:
    mock = Mock(spec=RetrievalService)
    mock.retrieve.return_value = [make_hit("account/password.md")]
    return mock


@pytest.fixture
def llm() -> Mock:
    mock = Mock(spec=LLMProvider)
    mock.generate.return_value = make_result()
    return mock


@pytest.fixture
def chat_request() -> ChatRequest:
    return ChatRequest(message="How can I reset my password?", top_k=3)


def make_service(
    retrieval: Mock,
    llm: Mock,
    max_distance: float = 0.4,
    max_tokens: int = 2000,
) -> ChatService:
    return ChatService(
        retrieval_service=cast(RetrievalService, retrieval),
        context_builder=ContextBuilder(
            encoding_name="o200k_base",
            max_tokens=max_tokens,
        ),
        prompt_builder=PromptBuilder(),
        llm_provider=cast(LLMProvider, llm),
        answer_validator=AnswerValidator(),
        max_distance=max_distance,
    )


@pytest.fixture
def service(retrieval: Mock, llm: Mock) -> ChatService:
    return make_service(retrieval, llm)


def assert_abstention(response: ChatResponse) -> None:
    assert response.answer == ABSTENTION_MESSAGE
    assert response.sources == []


def test_invalid_max_distance(retrieval: Mock, llm: Mock) -> None:
    with pytest.raises(ValueError):
        make_service(retrieval, llm, max_distance=-0.1)


def test_generate_answer(
    service: ChatService,
    retrieval: Mock,
    llm: Mock,
    chat_request: ChatRequest,
) -> None:
    original = chat_request.model_dump()

    response = service.generate_answer(chat_request)

    assert response.answer == "Reset your password. [Source 1]"
    assert response.sources == ["Source 1: account/password.md"]
    assert chat_request.model_dump() == original

    retrieval.retrieve.assert_called_once_with(
        query=chat_request.message,
        top_k=chat_request.top_k,
    )

    llm.generate.assert_called_once()

    prompt = llm.generate.call_args.kwargs["prompt"]
    payload = json.loads(prompt.user_message)

    assert payload["question"] == chat_request.message
    assert "Content of account/password.md" in payload["context"]


def test_only_relevant_and_cited_sources_returned(
    retrieval: Mock,
    llm: Mock,
    chat_request: ChatRequest,
) -> None:
    retrieval.retrieve.return_value = [
        make_hit("excluded.md", distance=0.3),
        make_hit("password.md", distance=0.2),
        make_hit("refund.md", distance=0.1),
    ]

    service = make_service(retrieval, llm, max_distance=0.2)

    response = service.generate_answer(chat_request)

    prompt = llm.generate.call_args.kwargs["prompt"]
    payload = json.loads(prompt.user_message)

    assert payload["allowed_sources"] == ["Source 1", "Source 2"]
    assert "excluded.md" not in payload["context"]
    assert "password.md" in payload["context"]
    assert "refund.md" in payload["context"]

    assert response.sources == ["Source 1: password.md"]


@pytest.mark.parametrize(
    "hits,max_tokens",
    [
        ([], 2000),
        ([make_hit("irrelevant.md", distance=0.9)], 2000),
        ([make_hit("large.md")], 1),
    ],
    ids=["empty-retrieval", "irrelevant", "token-budget"],
)
def test_no_context_skips_generation(
    retrieval: Mock,
    llm: Mock,
    chat_request: ChatRequest,
    hits: list[SearchHit],
    max_tokens: int,
) -> None:
    retrieval.retrieve.return_value = hits
    service = make_service(retrieval, llm, max_tokens=max_tokens)

    response = service.generate_answer(chat_request)

    assert_abstention(response)
    llm.generate.assert_not_called()


@pytest.mark.parametrize(
    "answer,status",
    [
        ("I don't know.", "abstained"),
        ("Answer without citations.", "answered"),
        ("Invented information. [Source 999]", "answered"),
    ],
    ids=["model-abstained", "missing-citations", "invalid-citations"],
)
def test_rejected_answer(
    service: ChatService,
    llm: Mock,
    chat_request: ChatRequest,
    answer: str,
    status: LLMStatus,
) -> None:
    llm.generate.return_value = make_result(answer, status)

    response = service.generate_answer(chat_request)

    assert_abstention(response)
    llm.generate.assert_called_once()


def test_excluded_source_cannot_be_cited(
    service: ChatService,
    retrieval: Mock,
    llm: Mock,
    chat_request: ChatRequest,
) -> None:
    retrieval.retrieve.return_value = [
        make_hit("password.md"),
        make_hit("excluded.md", distance=0.9),
    ]
    llm.generate.return_value = make_result("Fake answer. [Source 2]")

    response = service.generate_answer(chat_request)

    assert_abstention(response)
    llm.generate.assert_called_once()


@pytest.mark.parametrize(
    "error",
    [
        RetrievalError("Retrieval failed"),
        RuntimeError("Unexpected failure"),
    ],
)
def test_retrieval_failure_skips_generation(
    service: ChatService,
    retrieval: Mock,
    llm: Mock,
    chat_request: ChatRequest,
    error: Exception,
) -> None:
    retrieval.retrieve.side_effect = error

    with pytest.raises(type(error)) as exc_info:
        service.generate_answer(chat_request)

    assert exc_info.value is error
    llm.generate.assert_not_called()


@pytest.mark.parametrize(
    "error",
    [
        LLMRequestError("Request failed"),
        LLMResponseError("Invalid response"),
        LLMIncompleteResponseError("Incomplete response"),
        LLMRefusalError("Model refused"),
        RuntimeError("Unexpected failure"),
    ],
)
def test_generation_errors_propagate(
    service: ChatService,
    llm: Mock,
    chat_request: ChatRequest,
    error: Exception,
) -> None:
    llm.generate.side_effect = error

    with pytest.raises(type(error)) as exc_info:
        service.generate_answer(chat_request)

    assert exc_info.value is error


def test_requests_do_not_share_sources(
    service: ChatService,
    retrieval: Mock,
    llm: Mock,
) -> None:
    retrieval.retrieve.side_effect = [
        [make_hit("password.md")],
        [make_hit("refund.md")],
        [],
    ]

    llm.generate.side_effect = [
        make_result("Reset password. [Source 1]"),
        make_result("Refund policy. [Source 1]"),
    ]

    first = service.generate_answer(ChatRequest(message="Password"))
    second = service.generate_answer(ChatRequest(message="Refund"))
    third = service.generate_answer(ChatRequest(message="Unknown"))

    assert first.sources == ["Source 1: password.md"]
    assert second.sources == ["Source 1: refund.md"]
    assert_abstention(third)

    assert llm.generate.call_count == 2