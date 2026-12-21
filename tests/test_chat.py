from collections.abc import Iterator
from contextlib import contextmanager
from typing import cast
from unittest.mock import Mock, call, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from supportops.answers.validator import ABSTENTION_MESSAGE
from supportops.api.dependencies import get_chat_service
from supportops.config import AppConfig
from supportops.llm.exceptions import (
    LLMIncompleteResponseError,
    LLMRefusalError,
    LLMRequestError,
    LLMResponseError,
)
from supportops.main import create_app
from supportops.schemas import ChatRequest, ChatResponse
from supportops.services.chat import ChatService
from supportops.services.exceptions import RetrievalError


@pytest.mark.parametrize(
    "payload,expected_status",
    [
        ({"message": "Hello"}, 200),
        ({"message": "Hello", "top_k": 1}, 200),
        ({"message": "Hello", "top_k": 20}, 200),
        ({"message": ""}, 422),
        ({"message": None}, 422),
        ({"message": "   "}, 422),
        ({"message": 123}, 422),
        ({"message": "A" * 2001}, 422),
        ({"message": "Hello", "top_k": 0}, 422),
        ({"message": "Hello", "top_k": 21}, 422),
        ({"message": "Hello", "top_k": "5"}, 422),
        ({"message": "Hello", "top_k": True}, 422),
        ({"message": "Hello", "top_k": 1.5}, 422),
        ({}, 422),
        ({"message": "A"}, 200),
        ({"message": "A" * 2000}, 200),
    ],
)
def test_chat_status_code(
    client: TestClient,
    chat_service: Mock,
    payload: dict[str, object],
    expected_status: int,
) -> None:
    response = client.post("/chat", json=payload)

    assert response.status_code == expected_status

    if expected_status == 422:
        chat_service.generate_answer.assert_not_called()
    else:
        chat_service.generate_answer.assert_called_once()


def test_chat_response(
    client: TestClient,
    chat_service: Mock,
) -> None:
    response = client.post(
        "/chat",
        json={
            "message": "How can I reset my password?",
            "top_k": 3,
        },
    )

    assert response.status_code == 200

    assert response.json() == {
        "answer": "Test answer. [Source 1]",
        "sources": ["Source 1: account/password_reset.md"],
    }

    chat_service.generate_answer.assert_called_once_with(
        ChatRequest(
            message="How can I reset my password?",
            top_k=3,
        )
    )


def test_chat_request_default_top_k() -> None:
    request = ChatRequest(message="Hello")

    assert request.top_k == 5


def test_chat_request_strip_whitespace() -> None:
    request = ChatRequest(message="   Hello World   ")

    assert request.message == "Hello World"


def test_normalized_request_passed_to_service(
    client: TestClient,
    chat_service: Mock,
) -> None:
    response = client.post(
        "/chat",
        json={"message": "   Hello World   "},
    )

    assert response.status_code == 200

    chat_service.generate_answer.assert_called_once_with(
        ChatRequest(
            message="Hello World",
            top_k=5,
        )
    )


def test_chat_abstention(
    client: TestClient,
    chat_service: Mock,
) -> None:
    chat_service.generate_answer.return_value = ChatResponse(
        answer=ABSTENTION_MESSAGE,
        sources=[],
    )

    response = client.post(
        "/chat",
        json={"message": "What is the capital of France?"},
    )

    assert response.status_code == 200

    assert response.json() == {
        "answer": ABSTENTION_MESSAGE,
        "sources": [],
    }

    chat_service.generate_answer.assert_called_once()


@pytest.mark.parametrize(
    "exception_type,expected_status,expected_detail",
    [
        (
            RetrievalError,
            503,
            "Service temporarily unavailable",
        ),
        (
            LLMRequestError,
            503,
            "Service temporarily unavailable",
        ),
        (
            LLMResponseError,
            502,
            "Invalid response from upstream service",
        ),
        (
            LLMIncompleteResponseError,
            502,
            "Invalid response from upstream service",
        ),
    ],
)
def test_chat_exception_mapping(
    client: TestClient,
    chat_service: Mock,
    exception_type: type[Exception],
    expected_status: int,
    expected_detail: str,
) -> None:
    internal_message = "Sensitive internal error details"

    chat_service.generate_answer.side_effect = exception_type(
        internal_message,
    )

    response = client.post(
        "/chat",
        json={"message": "Hello"},
    )

    assert response.status_code == expected_status
    assert response.json() == {"detail": expected_detail}

    assert internal_message not in response.text
    assert exception_type.__name__ not in response.text

    chat_service.generate_answer.assert_called_once()


def test_chat_refusal(client: TestClient, chat_service: Mock) -> None:
    chat_service.generate_answer.side_effect = LLMRefusalError("private reason")
    response = client.post("/chat", json={"message": "Hello"})

    assert response.status_code == 200
    assert response.json() == {
        "answer": "I cannot assist with this request.",
        "sources": [],
    }
    chat_service.generate_answer.assert_called_once()


def test_unexpected_programming_error_is_not_hidden(
    client: TestClient,
    chat_service: Mock,
) -> None:
    chat_service.generate_answer.side_effect = RuntimeError("Unexpected programming error")

    with pytest.raises(
        RuntimeError,
        match="Unexpected programming error",
    ):
        client.post(
            "/chat",
            json={"message": "Hello"},
        )


def test_chat_dependency_override(
    app: FastAPI,
    client: TestClient,
    chat_service: Mock,
) -> None:
    override_service = Mock(spec=ChatService)

    override_service.generate_answer.return_value = ChatResponse(
        answer="Override answer. [Source 1]",
        sources=["Source 1: test-document.md"],
    )

    def get_override_service() -> ChatService:
        return cast(ChatService, override_service)

    try:
        app.dependency_overrides[get_chat_service] = get_override_service

        response = client.post(
            "/chat",
            json={
                "message": "   Hello   ",
                "top_k": 3,
            },
        )

        assert response.status_code == 200

        assert response.json() == {
            "answer": "Override answer. [Source 1]",
            "sources": ["Source 1: test-document.md"],
        }

        override_service.generate_answer.assert_called_once_with(
            ChatRequest(
                message="Hello",
                top_k=3,
            )
        )

        chat_service.generate_answer.assert_not_called()

    finally:
        app.dependency_overrides.pop(get_chat_service, None)

    assert get_chat_service not in app.dependency_overrides

    response = client.post(
        "/chat",
        json={"message": "Hello"},
    )

    assert response.status_code == 200
    assert response.json()["answer"] == "Test answer. [Source 1]"

    chat_service.generate_answer.assert_called_once()


def test_multiple_requests_are_independent(
    client: TestClient,
    chat_service: Mock,
) -> None:
    chat_service.generate_answer.side_effect = [
        ChatResponse(
            answer="First answer. [Source 1]",
            sources=["Source 1: first.md"],
        ),
        ChatResponse(
            answer="Second answer. [Source 1]",
            sources=["Source 1: second.md"],
        ),
    ]

    first_response = client.post(
        "/chat",
        json={"message": "First question"},
    )

    second_response = client.post(
        "/chat",
        json={"message": "Second question"},
    )

    assert first_response.status_code == 200
    assert second_response.status_code == 200

    assert first_response.json() == {
        "answer": "First answer. [Source 1]",
        "sources": ["Source 1: first.md"],
    }

    assert second_response.json() == {
        "answer": "Second answer. [Source 1]",
        "sources": ["Source 1: second.md"],
    }

    assert chat_service.generate_answer.call_args_list == [
        call(ChatRequest(message="First question")),
        call(ChatRequest(message="Second question")),
    ]


def test_lifespan_initializes_and_releases_service(
    chat_service: Mock,
) -> None:
    events: list[str] = []

    @contextmanager
    def service_factory(
        config: AppConfig,
    ) -> Iterator[ChatService]:
        events.append("startup")

        try:
            yield cast(ChatService, chat_service)
        finally:
            events.append("shutdown")

    app = create_app(
        service_factory=service_factory,
    )

    assert events == []
    assert not hasattr(app.state, "chat_service")

    with TestClient(app) as client:
        assert events == ["startup"]
        assert app.state.chat_service is chat_service

        first = client.post(
            "/chat",
            json={"message": "First"},
        )

        second = client.post(
            "/chat",
            json={"message": "Second"},
        )

        assert first.status_code == 200
        assert second.status_code == 200

        assert events == ["startup"]
        assert chat_service.generate_answer.call_count == 2

    assert events == ["startup", "shutdown"]
    assert not hasattr(app.state, "chat_service")


def test_custom_configuration_passed_to_factory(
    chat_service: Mock,
) -> None:
    config = AppConfig(
        max_distance=0.5,
        max_context_tokens=1500,
        max_output_tokens=256,
    )

    received_configs: list[AppConfig] = []

    @contextmanager
    def service_factory(
        app_config: AppConfig,
    ) -> Iterator[ChatService]:
        received_configs.append(app_config)
        yield cast(ChatService, chat_service)

    app = create_app(
        config=config,
        service_factory=service_factory,
    )

    with TestClient(app) as client:
        response = client.get("/health")

        assert response.status_code == 200

    assert len(received_configs) == 1
    assert received_configs[0] is config


def test_test_application_does_not_create_production_clients(
    app: FastAPI,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with (
        patch("supportops.bootstrap.OpenAI") as openai_client,
        patch("supportops.bootstrap.chromadb.PersistentClient") as chroma_client,
        TestClient(app) as client,
    ):
        health = client.get("/health")

        chat = client.post(
            "/chat",
            json={"message": "Hello"},
        )

        assert health.status_code == 200
        assert health.json() == {"status": "ok"}
        assert chat.status_code == 200

        openai_client.assert_not_called()
        chroma_client.assert_not_called()


def test_application_factory_creates_independent_apps() -> None:
    first_app = create_app()
    second_app = create_app()

    assert first_app is not second_app
    assert first_app.state is not second_app.state
    assert first_app.dependency_overrides is not second_app.dependency_overrides


def test_application_title(app: FastAPI) -> None:
    assert app.title == "SupportOps RAG Agent"
