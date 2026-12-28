from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple
from unittest.mock import MagicMock, patch

import pytest
from pydantic import SecretStr

from supportops.bootstrap import build_chat_service, build_services
from supportops.config import AppConfig
from supportops.context.builder import ContextBuilder
from supportops.embeddings.openai_provider import OpenAIEmbeddingProvider
from supportops.llm.openai_provider import OpenAILLMProvider
from supportops.services.chat import ChatService


class BootstrapMocks(NamedTuple):
    openai: MagicMock
    chroma: MagicMock
    store: MagicMock


@pytest.fixture
def config(tmp_path: Path) -> AppConfig:
    return AppConfig(
        chroma_path=tmp_path / "chroma",
        actions_db_path=tmp_path / "actions" / "actions.db",
        collection_name="test_collection",
        llm_model="test-model",
        reasoning_effort="medium",
        context_encoding="cl100k_base",
        max_context_tokens=1500,
        max_output_tokens=400,
        max_distance=0.35,
        timeout=15.0,
        max_retries=1,
    )


@pytest.fixture
def mocks(config: AppConfig) -> Iterator[BootstrapMocks]:
    with (
        patch("supportops.bootstrap.OpenAI") as openai,
        patch("supportops.bootstrap.chromadb.PersistentClient") as chroma,
        patch("supportops.bootstrap.ChromaVectorStore") as store,
        patch("supportops.context.builder.get_encoding"),
    ):
        provider = OpenAIEmbeddingProvider(
            client=openai.return_value.__enter__.return_value,
        )

        store.return_value.embedding_model = provider.model
        store.return_value.dimensions = provider.dimensions

        yield BootstrapMocks(openai, chroma, store)


def test_build_chat_service(
    config: AppConfig,
    mocks: BootstrapMocks,
) -> None:
    manager = mocks.openai.return_value
    client = manager.__enter__.return_value
    chroma = mocks.chroma.return_value
    store = mocks.store.return_value

    with build_chat_service(config) as service:
        assert isinstance(service, ChatService)

        manager.__exit__.assert_not_called()
        chroma.close.assert_not_called()

        store.query.assert_not_called()
        store.upsert.assert_not_called()
        store.delete_chunks.assert_not_called()

        client.embeddings.create.assert_not_called()
        client.responses.create.assert_not_called()

    chroma.close.assert_called_once_with()
    manager.__exit__.assert_called_once()


def test_client_configuration(
    config: AppConfig,
    mocks: BootstrapMocks,
) -> None:
    with build_chat_service(config):
        mocks.openai.assert_called_once_with(
            timeout=config.timeout,
            max_retries=config.max_retries,
        )

        mocks.chroma.assert_called_once_with(
            path=str(config.chroma_path),
        )

        kwargs = mocks.store.call_args.kwargs

        assert kwargs["client"] is mocks.chroma.return_value
        assert kwargs["collection_name"] == config.collection_name
        assert kwargs["embedding_model"] == config.embedding_model


def test_provider_configuration(
    config: AppConfig,
    mocks: BootstrapMocks,
) -> None:
    with (
        patch(
            "supportops.bootstrap.OpenAIEmbeddingProvider",
            wraps=OpenAIEmbeddingProvider,
        ) as embedding,
        patch(
            "supportops.bootstrap.OpenAILLMProvider",
            wraps=OpenAILLMProvider,
        ) as llm,
        patch(
            "supportops.bootstrap.ContextBuilder",
            wraps=ContextBuilder,
        ) as context,
        patch(
            "supportops.bootstrap.ChatService",
            wraps=ChatService,
        ) as chat,
        build_chat_service(config),
    ):
        client = mocks.openai.return_value.__enter__.return_value

        assert embedding.call_args.kwargs["client"] is client
        assert llm.call_args.kwargs["client"] is client

        llm_kwargs = llm.call_args.kwargs
        assert llm_kwargs["model"] == config.llm_model
        assert llm_kwargs["reasoning_effort"] == config.reasoning_effort
        assert llm_kwargs["max_output_tokens"] == config.max_output_tokens

        context_kwargs = context.call_args.kwargs
        assert context_kwargs["encoding_name"] == config.context_encoding
        assert context_kwargs["max_tokens"] == config.max_context_tokens

        assert chat.call_args.kwargs["max_distance"] == config.max_distance


def test_store_uses_provider_dimensions(
    config: AppConfig,
    mocks: BootstrapMocks,
) -> None:
    with patch("supportops.bootstrap.OpenAIEmbeddingProvider") as embedding:
        embedding.return_value.model = config.embedding_model
        embedding.return_value.dimensions = 768
        mocks.store.return_value.dimensions = 768

        with build_chat_service(config):
            assert mocks.store.call_args.kwargs["dimensions"] == 768


def test_unsupported_embedding_model_rejected(
    mocks: BootstrapMocks,
) -> None:
    config = AppConfig(embedding_model="unsupported-model")

    with pytest.raises(ValueError), build_chat_service(config):
        pytest.fail("Unsupported embedding model was accepted")

    mocks.chroma.assert_not_called()
    mocks.openai.return_value.__exit__.assert_called_once()


def test_resources_closed_after_runtime_error(
    config: AppConfig,
    mocks: BootstrapMocks,
) -> None:
    error = RuntimeError("Application failure")

    with pytest.raises(RuntimeError) as exc_info, build_chat_service(config):
        raise error

    assert exc_info.value is error
    mocks.chroma.return_value.close.assert_called_once_with()
    mocks.openai.return_value.__exit__.assert_called_once()


@pytest.mark.parametrize("component", ["openai", "chroma", "store"])
def test_initialization_failure_releases_acquired_resources(
    config: AppConfig,
    mocks: BootstrapMocks,
    component: str,
) -> None:
    error = RuntimeError("Initialization failure")
    getattr(mocks, component).side_effect = error

    with pytest.raises(RuntimeError) as exc_info, build_chat_service(config):
        pytest.fail("Initialization should have failed")

    assert exc_info.value is error

    if component == "openai":
        mocks.chroma.assert_not_called()
    else:
        mocks.openai.return_value.__exit__.assert_called_once()

    if component == "store":
        mocks.chroma.return_value.close.assert_called_once_with()


def test_openai_closed_when_chroma_cleanup_fails(
    config: AppConfig,
    mocks: BootstrapMocks,
) -> None:
    error = RuntimeError("Chroma cleanup failure")
    mocks.chroma.return_value.close.side_effect = error

    with pytest.raises(RuntimeError) as exc_info, build_chat_service(config):
        pass

    assert exc_info.value is error
    mocks.openai.return_value.__exit__.assert_called_once()


def test_chroma_without_close_method(
    config: AppConfig,
    mocks: BootstrapMocks,
) -> None:
    mocks.chroma.return_value = object()

    with build_chat_service(config) as service:
        assert isinstance(service, ChatService)

    mocks.openai.return_value.__exit__.assert_called_once()


def test_build_services_without_tokens(
    config: AppConfig,
    mocks: BootstrapMocks,
) -> None:
    with build_services(config) as services:
        assert isinstance(services.chat, ChatService)
        assert services.agent_chat is None
        assert services.actions is None

    assert not config.actions_db_path.exists()


def test_build_services_with_token(
    config: AppConfig,
    mocks: BootstrapMocks,
) -> None:
    config = config.model_copy(
        update={"readonly_token": SecretStr("test-readonly-token")},
    )

    with build_services(config) as services:
        assert services.agent_chat is not None
        assert services.actions is not None
        assert config.actions_db_path.is_file()
