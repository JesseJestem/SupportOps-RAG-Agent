import json
from typing import cast
from unittest.mock import Mock

import pytest

from supportops.answers.validator import (
    ABSTENTION_MESSAGE,
    AnswerValidator,
)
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
from supportops.prompts.models import PromptResult
from supportops.schemas import ChatRequest, ChatResponse
from supportops.services.chat import ChatService
from supportops.services.exceptions import RetrievalError
from supportops.services.retrieval import RetrievalService
from supportops.storage.models import SearchHit


def make_hit(
    source: str,
    content: str,
    distance: float = 0.1,
    chunk_index: int = 0,
) -> SearchHit:
    chunk = Chunk(
        chunk_id=f"{source}::{chunk_index}",
        document_id=source,
        title=source,
        source=source,
        category="account",
        file_type="md",
        content=content,
        chunk_index=chunk_index,
        start_char=0,
        end_char=len(content),
    )

    return SearchHit(
        chunk=chunk,
        distance=distance,
    )


def make_llm_result(
    answer: str = "Reset your password. [Source 1]",
    status: LLMStatus = "answered",
) -> LLMResult:
    return LLMResult(
        answer=answer,
        status=status,
        model="gpt-4o-mini",
        response_id="resp_test",
        usage=None,
    )


def assert_abstention(response: ChatResponse) -> None:
    assert isinstance(response, ChatResponse)
    assert response.answer == ABSTENTION_MESSAGE
    assert response.sources == []


def fake_count_tokens(
    text: str,
    model: str,
) -> int:
    return len(text)


@pytest.fixture(autouse=True)
def offline_tokenizer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "supportops.context.builder.get_encoding",
        Mock(return_value=object()),
    )

    monkeypatch.setattr(
        "supportops.context.builder.count_tokens",
        fake_count_tokens,
    )


@pytest.fixture
def retrieval_service() -> Mock:
    retrieval = Mock(spec=RetrievalService)

    retrieval.retrieve.return_value = [
        make_hit(
            source="account/password_reset.md",
            content="Reset your password in account settings.",
            distance=0.1,
        )
    ]

    return retrieval


@pytest.fixture
def llm_provider() -> Mock:
    provider = Mock(spec=LLMProvider)

    provider.generate.return_value = make_llm_result()

    return provider


@pytest.fixture
def chat_request() -> ChatRequest:
    return ChatRequest(
        message="How can I reset my password?",
        top_k=3,
    )


def make_service(
    retrieval_service: Mock,
    llm_provider: Mock,
    max_distance: float = 0.4,
    max_tokens: int = 2000,
) -> ChatService:
    return ChatService(
        retrieval_service=cast(
            RetrievalService,
            retrieval_service,
        ),
        context_builder=ContextBuilder(
            model="gpt-4o-mini",
            max_tokens=max_tokens,
        ),
        prompt_builder=PromptBuilder(),
        llm_provider=cast(
            LLMProvider,
            llm_provider,
        ),
        answer_validator=AnswerValidator(),
        max_distance=max_distance,
    )


@pytest.fixture
def service(
    retrieval_service: Mock,
    llm_provider: Mock,
) -> ChatService:
    return make_service(
        retrieval_service,
        llm_provider,
    )


def get_generated_prompt(
    llm_provider: Mock,
) -> PromptResult:
    llm_provider.generate.assert_called_once()

    args, kwargs = llm_provider.generate.call_args

    prompt = kwargs["prompt"] if "prompt" in kwargs else args[0]

    assert isinstance(prompt, PromptResult)

    return prompt


# Constructor validation


@pytest.mark.parametrize(
    "max_distance",
    [
        -0.1,
        2.1,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_max_distance_value(
    retrieval_service: Mock,
    llm_provider: Mock,
    max_distance: float,
) -> None:
    with pytest.raises(ValueError):
        make_service(
            retrieval_service,
            llm_provider,
            max_distance=max_distance,
        )

    retrieval_service.retrieve.assert_not_called()
    llm_provider.generate.assert_not_called()


@pytest.mark.parametrize(
    "max_distance",
    [True, False, "0.4", None, []],
)
def test_invalid_max_distance_type(
    retrieval_service: Mock,
    llm_provider: Mock,
    max_distance: object,
) -> None:
    with pytest.raises(TypeError):
        make_service(
            retrieval_service,
            llm_provider,
            max_distance=cast(float, max_distance),
        )

    retrieval_service.retrieve.assert_not_called()
    llm_provider.generate.assert_not_called()


@pytest.mark.parametrize(
    "max_distance",
    [0, 0.4, 1.0, 2.0],
)
def test_valid_max_distance(
    retrieval_service: Mock,
    llm_provider: Mock,
    max_distance: float,
) -> None:
    result = make_service(
        retrieval_service,
        llm_provider,
        max_distance=max_distance,
    )

    assert isinstance(result, ChatService)
    retrieval_service.retrieve.assert_not_called()
    llm_provider.generate.assert_not_called()


# Happy path


def test_generate_answer(
    service: ChatService,
    chat_request: ChatRequest,
    retrieval_service: Mock,
    llm_provider: Mock,
) -> None:
    response = service.generate_answer(chat_request)

    assert isinstance(response, ChatResponse)

    assert response.answer == "Reset your password. [Source 1]"

    assert response.sources == [
        "Source 1: account/password_reset.md",
    ]

    retrieval_service.retrieve.assert_called_once_with(
        query=chat_request.message,
        top_k=chat_request.top_k,
    )

    llm_provider.generate.assert_called_once()


@pytest.mark.parametrize(
    "top_k",
    [1, 5, 10, 20],
)
def test_forward_top_k(
    service: ChatService,
    retrieval_service: Mock,
    top_k: int,
) -> None:
    request = ChatRequest(
        message="Password reset",
        top_k=top_k,
    )

    service.generate_answer(request)

    retrieval_service.retrieve.assert_called_once_with(
        query="Password reset",
        top_k=top_k,
    )


def test_forward_normalized_question(
    service: ChatService,
    retrieval_service: Mock,
    llm_provider: Mock,
) -> None:
    request = ChatRequest(
        message="   Password reset   ",
    )

    service.generate_answer(request)

    retrieval_service.retrieve.assert_called_once_with(
        query="Password reset",
        top_k=5,
    )

    prompt = get_generated_prompt(llm_provider)

    payload = json.loads(prompt.user_message)

    assert payload["question"] == "Password reset"


def test_prompt_contains_retrieved_context(
    service: ChatService,
    chat_request: ChatRequest,
    llm_provider: Mock,
) -> None:
    service.generate_answer(chat_request)

    prompt = get_generated_prompt(llm_provider)

    payload = json.loads(prompt.user_message)

    assert payload["question"] == chat_request.message
    assert payload["allowed_sources"] == ["Source 1"]

    assert "account/password_reset.md" in payload["context"]
    assert "Reset your password in account settings." in payload["context"]
    assert "[Source 1]" in payload["context"]

    assert prompt.developer_message.strip()


def test_relevance_threshold_applied(
    service: ChatService,
    chat_request: ChatRequest,
    retrieval_service: Mock,
    llm_provider: Mock,
) -> None:
    retrieval_service.retrieve.return_value = [
        make_hit(
            "account/password_reset.md",
            "Relevant password information.",
            distance=0.1,
        ),
        make_hit(
            "billing/refund_policy.md",
            "Irrelevant refund information.",
            distance=0.9,
        ),
    ]

    response = service.generate_answer(chat_request)

    prompt = get_generated_prompt(llm_provider)

    payload = json.loads(prompt.user_message)

    assert "Relevant password information." in payload["context"]
    assert "Irrelevant refund information." not in payload["context"]
    assert "billing/refund_policy.md" not in payload["context"]

    assert payload["allowed_sources"] == ["Source 1"]

    assert response.sources == [
        "Source 1: account/password_reset.md",
    ]


def test_exact_distance_threshold_accepted(
    service: ChatService,
    chat_request: ChatRequest,
    retrieval_service: Mock,
    llm_provider: Mock,
) -> None:
    retrieval_service.retrieve.return_value = [
        make_hit(
            "account/password_reset.md",
            "Password reset instructions.",
            distance=0.4,
        )
    ]

    response = service.generate_answer(chat_request)

    assert response.sources == [
        "Source 1: account/password_reset.md",
    ]

    llm_provider.generate.assert_called_once()


def test_custom_distance_threshold(
    retrieval_service: Mock,
    llm_provider: Mock,
    chat_request: ChatRequest,
) -> None:
    service = make_service(
        retrieval_service,
        llm_provider,
        max_distance=0.2,
    )

    retrieval_service.retrieve.return_value = [
        make_hit(
            "account/password_reset.md",
            "Password reset instructions.",
            distance=0.3,
        )
    ]

    response = service.generate_answer(chat_request)

    assert_abstention(response)
    llm_provider.generate.assert_not_called()


def test_only_cited_sources_returned(
    service: ChatService,
    chat_request: ChatRequest,
    retrieval_service: Mock,
    llm_provider: Mock,
) -> None:
    retrieval_service.retrieve.return_value = [
        make_hit(
            "account/password_reset.md",
            "Password reset instructions.",
        ),
        make_hit(
            "account/login.md",
            "Login instructions.",
        ),
        make_hit(
            "account/security.md",
            "Security instructions.",
        ),
    ]

    llm_provider.generate.return_value = make_llm_result(
        "Security details. [Source 3] Password reset. [Source 1] More security details. [Source 3]"
    )

    response = service.generate_answer(chat_request)

    assert response.sources == [
        "Source 3: account/security.md",
        "Source 1: account/password_reset.md",
    ]


def test_source_numbering_after_filtering(
    service: ChatService,
    chat_request: ChatRequest,
    retrieval_service: Mock,
    llm_provider: Mock,
) -> None:
    retrieval_service.retrieve.return_value = [
        make_hit(
            "billing/refund.md",
            "Irrelevant information.",
            distance=0.9,
        ),
        make_hit(
            "account/login.md",
            "Login instructions.",
            distance=0.1,
        ),
    ]

    llm_provider.generate.return_value = make_llm_result("Login instructions. [Source 1]")

    response = service.generate_answer(chat_request)

    assert response.sources == [
        "Source 1: account/login.md",
    ]


def test_source_numbering_after_token_budget(
    retrieval_service: Mock,
    llm_provider: Mock,
    chat_request: ChatRequest,
) -> None:
    service = make_service(
        retrieval_service,
        llm_provider,
        max_tokens=250,
    )

    retrieval_service.retrieve.return_value = [
        make_hit(
            "account/large.md",
            "A" * 500,
        ),
        make_hit(
            "account/small.md",
            "Short instructions.",
        ),
    ]

    llm_provider.generate.return_value = make_llm_result("Short instructions. [Source 1]")

    response = service.generate_answer(chat_request)

    prompt = get_generated_prompt(llm_provider)

    payload = json.loads(prompt.user_message)

    assert payload["allowed_sources"] == ["Source 1"]
    assert "account/large.md" not in payload["context"]

    assert response.sources == [
        "Source 1: account/small.md",
    ]


def test_public_response_contract(
    service: ChatService,
    chat_request: ChatRequest,
) -> None:
    response = service.generate_answer(chat_request)

    assert set(response.model_dump()) == {
        "answer",
        "sources",
    }


# Pre-generation abstention


def test_empty_retrieval_results(
    service: ChatService,
    chat_request: ChatRequest,
    retrieval_service: Mock,
    llm_provider: Mock,
) -> None:
    retrieval_service.retrieve.return_value = []

    response = service.generate_answer(chat_request)

    assert_abstention(response)

    retrieval_service.retrieve.assert_called_once()
    llm_provider.generate.assert_not_called()


def test_all_hits_filtered_out(
    service: ChatService,
    chat_request: ChatRequest,
    retrieval_service: Mock,
    llm_provider: Mock,
) -> None:
    retrieval_service.retrieve.return_value = [
        make_hit(
            "billing/refund.md",
            "Refund instructions.",
            distance=0.8,
        ),
        make_hit(
            "billing/subscription.md",
            "Subscription instructions.",
            distance=1.1,
        ),
    ]

    response = service.generate_answer(chat_request)

    assert_abstention(response)
    llm_provider.generate.assert_not_called()


def test_no_chunks_fit_token_budget(
    retrieval_service: Mock,
    llm_provider: Mock,
    chat_request: ChatRequest,
) -> None:
    service = make_service(
        retrieval_service,
        llm_provider,
        max_tokens=1,
    )

    response = service.generate_answer(chat_request)

    assert_abstention(response)
    llm_provider.generate.assert_not_called()


# Post-generation abstention


def test_model_abstained(
    service: ChatService,
    chat_request: ChatRequest,
    llm_provider: Mock,
) -> None:
    llm_provider.generate.return_value = make_llm_result(
        answer="I do not know.",
        status="abstained",
    )

    response = service.generate_answer(chat_request)

    assert_abstention(response)
    llm_provider.generate.assert_called_once()


def test_missing_citations(
    service: ChatService,
    chat_request: ChatRequest,
    llm_provider: Mock,
) -> None:
    llm_provider.generate.return_value = make_llm_result(
        "Reset your password using account settings."
    )

    response = service.generate_answer(chat_request)

    assert_abstention(response)
    llm_provider.generate.assert_called_once()


@pytest.mark.parametrize(
    "answer",
    [
        "Invalid information. [Source 999]",
        "Invalid information. [Source 0]",
        "Invalid information. [Source -1]",
        "Invalid information. [Source 1",
        "Invalid information. [source 1]",
        "Valid. [Source 1] Invalid. [Source 2]",
        "Valid. [Source 1] Invalid. [Source 999]",
    ],
)
def test_invalid_citations(
    service: ChatService,
    chat_request: ChatRequest,
    llm_provider: Mock,
    answer: str,
) -> None:
    llm_provider.generate.return_value = make_llm_result(
        answer,
    )

    response = service.generate_answer(chat_request)

    assert_abstention(response)
    assert response.answer != answer

    llm_provider.generate.assert_called_once()


def test_excluded_source_cannot_be_cited(
    service: ChatService,
    chat_request: ChatRequest,
    retrieval_service: Mock,
    llm_provider: Mock,
) -> None:
    retrieval_service.retrieve.return_value = [
        make_hit(
            "account/password.md",
            "Password instructions.",
            distance=0.1,
        ),
        make_hit(
            "billing/refund.md",
            "Refund instructions.",
            distance=0.9,
        ),
    ]

    llm_provider.generate.return_value = make_llm_result("Refund information. [Source 2]")

    response = service.generate_answer(chat_request)

    assert_abstention(response)
    llm_provider.generate.assert_called_once()


# Error handling


def test_retrieval_error_propagates(
    service: ChatService,
    chat_request: ChatRequest,
    retrieval_service: Mock,
    llm_provider: Mock,
) -> None:
    error = RetrievalError("Retrieval failed")

    retrieval_service.retrieve.side_effect = error

    with pytest.raises(RetrievalError) as exc_info:
        service.generate_answer(chat_request)

    assert exc_info.value is error

    retrieval_service.retrieve.assert_called_once()
    llm_provider.generate.assert_not_called()


@pytest.mark.parametrize(
    "error",
    [
        LLMRequestError("Request failed"),
        LLMResponseError("Invalid response"),
        LLMIncompleteResponseError("Incomplete response"),
        LLMRefusalError("Model refused"),
    ],
)
def test_llm_errors_propagate(
    service: ChatService,
    chat_request: ChatRequest,
    llm_provider: Mock,
    error: Exception,
) -> None:
    llm_provider.generate.side_effect = error

    with pytest.raises(type(error)) as exc_info:
        service.generate_answer(chat_request)

    assert exc_info.value is error

    llm_provider.generate.assert_called_once()


def test_unexpected_retrieval_error_not_hidden(
    service: ChatService,
    chat_request: ChatRequest,
    retrieval_service: Mock,
    llm_provider: Mock,
) -> None:
    error = RuntimeError("Unexpected retrieval error")

    retrieval_service.retrieve.side_effect = error

    with pytest.raises(RuntimeError) as exc_info:
        service.generate_answer(chat_request)

    assert exc_info.value is error

    llm_provider.generate.assert_not_called()


def test_unexpected_llm_error_not_hidden(
    service: ChatService,
    chat_request: ChatRequest,
    llm_provider: Mock,
) -> None:
    error = RuntimeError("Unexpected programming error")

    llm_provider.generate.side_effect = error

    with pytest.raises(RuntimeError) as exc_info:
        service.generate_answer(chat_request)

    assert exc_info.value is error

    llm_provider.generate.assert_called_once()


# Reliability


def test_request_not_mutated(
    service: ChatService,
    chat_request: ChatRequest,
) -> None:
    original = chat_request.model_dump()

    service.generate_answer(chat_request)

    assert chat_request.model_dump() == original


def test_generation_called_exactly_once(
    service: ChatService,
    chat_request: ChatRequest,
    retrieval_service: Mock,
    llm_provider: Mock,
) -> None:
    service.generate_answer(chat_request)

    retrieval_service.retrieve.assert_called_once()
    llm_provider.generate.assert_called_once()


def test_consecutive_requests_are_independent(
    service: ChatService,
    retrieval_service: Mock,
    llm_provider: Mock,
) -> None:
    retrieval_service.retrieve.side_effect = [
        [
            make_hit(
                "account/password.md",
                "Password instructions.",
            )
        ],
        [
            make_hit(
                "account/security.md",
                "Security instructions.",
            )
        ],
    ]

    llm_provider.generate.side_effect = [
        make_llm_result("Password instructions. [Source 1]"),
        make_llm_result("Security instructions. [Source 1]"),
    ]

    first = service.generate_answer(ChatRequest(message="Password reset"))

    second = service.generate_answer(ChatRequest(message="Security settings"))

    assert first.sources == [
        "Source 1: account/password.md",
    ]

    assert second.sources == [
        "Source 1: account/security.md",
    ]

    assert first.answer != second.answer

    assert retrieval_service.retrieve.call_count == 2
    assert llm_provider.generate.call_count == 2


def test_previous_sources_not_leaked_into_abstention(
    service: ChatService,
    retrieval_service: Mock,
    llm_provider: Mock,
) -> None:
    retrieval_service.retrieve.side_effect = [
        [
            make_hit(
                "account/password.md",
                "Password instructions.",
            )
        ],
        [],
    ]

    first = service.generate_answer(ChatRequest(message="Password reset"))

    second = service.generate_answer(ChatRequest(message="Unrelated question"))

    assert len(first.sources) == 1

    assert_abstention(second)

    assert retrieval_service.retrieve.call_count == 2
    llm_provider.generate.assert_called_once()


def test_service_recovers_after_generation_error(
    service: ChatService,
    chat_request: ChatRequest,
    llm_provider: Mock,
) -> None:
    llm_provider.generate.side_effect = [
        LLMRequestError("Temporary failure"),
        make_llm_result(),
    ]

    with pytest.raises(LLMRequestError):
        service.generate_answer(chat_request)

    response = service.generate_answer(chat_request)

    assert response.answer == "Reset your password. [Source 1]"
    assert response.sources == [
        "Source 1: account/password_reset.md",
    ]

    assert llm_provider.generate.call_count == 2
