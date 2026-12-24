from collections.abc import Iterator
from contextlib import contextmanager
from typing import cast
from unittest.mock import Mock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from supportops.config import AppConfig
from supportops.main import create_app
from supportops.schemas import ChatRequest
from supportops.services.chat import ChatService


@pytest.mark.parametrize(
    "message,top_k",
    [
        ("A", 1),
        ("A" * 2000, 20),
    ],
)
def test_chat_response(
    client: TestClient,
    chat_service: Mock,
    message: str,
    top_k: int,
) -> None:
    response = client.post(
        "/chat",
        json={"message": message, "top_k": top_k},
    )

    assert response.status_code == 200
    assert response.json() == {
        "answer": "Test answer. [Source 1]",
        "sources": ["Source 1: account/password_reset.md"],
    }

    chat_service.generate_answer.assert_called_once_with(
        ChatRequest(message=message, top_k=top_k)
    )


def test_chat_normalizes_request(
    client: TestClient,
    chat_service: Mock,
) -> None:
    response = client.post("/chat", json={"message": "  Hello  "})

    assert response.status_code == 200

    chat_service.generate_answer.assert_called_once()

    request = chat_service.generate_answer.call_args.args[0]

    assert request.message == "Hello"
    assert request.top_k == 5


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"message": "   "},
        {"message": 123},
        {"message": "A" * 2001},
        {"message": "Hello", "top_k": 0},
        {"message": "Hello", "top_k": 21},
        {"message": "Hello", "top_k": "5"},
        {"message": "Hello", "top_k": True},
    ],
)
def test_invalid_chat_request(
    client: TestClient,
    chat_service: Mock,
    payload: dict[str, object],
) -> None:
    response = client.post("/chat", json=payload)

    assert response.status_code == 422
    chat_service.generate_answer.assert_not_called()


def test_unexpected_programming_error_is_not_hidden(
    client: TestClient,
    chat_service: Mock,
) -> None:
    chat_service.generate_answer.side_effect = RuntimeError("Unexpected error")

    with pytest.raises(RuntimeError, match="Unexpected error"):
        client.post("/chat", json={"message": "Hello"})


def test_application_lifespan(chat_service: Mock) -> None:
    config = AppConfig(max_distance=0.5)
    events: list[str] = []

    @contextmanager
    def service_factory(app_config: AppConfig) -> Iterator[ChatService]:
        assert app_config == config
        events.append("startup")

        try:
            yield cast(ChatService, chat_service)
        finally:
            events.append("shutdown")

    app = create_app(config=config, service_factory=service_factory)

    assert events == []

    with TestClient(app) as client:
        for message in ("First", "Second"):
            response = client.post("/chat", json={"message": message})
            assert response.status_code == 200

        assert events == ["startup"]
        assert chat_service.generate_answer.call_count == 2

    assert events == ["startup", "shutdown"]
    assert not hasattr(app.state, "chat_service")


def test_application_does_not_create_production_clients(
    app: FastAPI,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with (
        patch("supportops.bootstrap.OpenAI") as openai_client,
        patch("supportops.bootstrap.chromadb.PersistentClient") as chroma_client,
        TestClient(app) as client,
    ):
        response = client.post("/chat", json={"message": "Hello"})

        assert response.status_code == 200
        openai_client.assert_not_called()
        chroma_client.assert_not_called()