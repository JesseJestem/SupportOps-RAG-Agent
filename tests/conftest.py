from collections.abc import Iterator
from contextlib import AbstractContextManager, nullcontext
from typing import cast
from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from supportops.config import AppConfig
from supportops.main import create_app
from supportops.schemas import ChatResponse
from supportops.services.chat import ChatService


@pytest.fixture
def chat_service() -> Mock:
    service = Mock(spec=ChatService)

    service.generate_answer.return_value = ChatResponse(
        answer="Test answer. [Source 1]",
        sources=["Source 1: account/password_reset.md"],
    )

    return service


@pytest.fixture
def app(chat_service: Mock) -> FastAPI:
    def test_service_factory(
        config: AppConfig,
    ) -> AbstractContextManager[ChatService]:
        return nullcontext(cast(ChatService, chat_service))

    return create_app(
        service_factory=test_service_factory,
    )


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client
