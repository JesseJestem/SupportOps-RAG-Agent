from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from supportops.bootstrap import build_chat_service
from supportops.config import AppConfig
from supportops.services.chat import ChatService


@pytest.fixture
def config(tmp_path: Path) -> AppConfig:
    return AppConfig(
        chroma_path=tmp_path / "chroma",
        collection_name="test_knowledge_base",
        embedding_model="text-embedding-3-small",
        llm_model="custom-llm-model",
        reasoning_effort="medium",
        context_encoding="cl100k_base",
        max_context_tokens=1500,
        max_output_tokens=400,
        max_distance=0.35,
        timeout=15.0,
        max_retries=1,
    )


@pytest.fixture
def mocks() -> Iterator[dict[str, MagicMock]]:
    targets = {
        "openai": "supportops.bootstrap.OpenAI",
        "chroma": "supportops.bootstrap.chromadb.PersistentClient",
        "embedding": "supportops.bootstrap.OpenAIEmbeddingProvider",
        "store": "supportops.bootstrap.ChromaVectorStore",
        "retrieval": "supportops.bootstrap.RetrievalService",
        "llm": "supportops.bootstrap.OpenAILLMProvider",
        "context": "supportops.bootstrap.ContextBuilder",
        "prompt": "supportops.bootstrap.PromptBuilder",
        "validator": "supportops.bootstrap.AnswerValidator",
        "chat": "supportops.bootstrap.ChatService",
    }

    with ExitStack() as stack:
        components: dict[str, MagicMock] = {}

        for name, target in targets.items():
            components[name] = stack.enter_context(patch(target))

        openai_manager = components["openai"].return_value

        openai_manager.__enter__.return_value = MagicMock(
            name="openai_client",
        )

        openai_manager.__exit__.return_value = False

        components["embedding"].return_value.model = "text-embedding-3-small"

        components["embedding"].return_value.dimensions = 1536

        components["llm"].return_value.model = "gpt-4o-mini"

        yield components


def test_build_chat_service(
    config: AppConfig,
    mocks: dict[str, MagicMock],
) -> None:
    with build_chat_service(config) as service:
        assert service is mocks["chat"].return_value

    for component in mocks.values():
        component.assert_called_once()


def test_openai_client_configuration(
    config: AppConfig,
    mocks: dict[str, MagicMock],
) -> None:
    with build_chat_service(config):
        mocks["openai"].assert_called_once_with(
            timeout=config.timeout,
            max_retries=config.max_retries,
        )


def test_openai_client_is_shared_between_providers(
    config: AppConfig,
    mocks: dict[str, MagicMock],
) -> None:
    with build_chat_service(config):
        client = mocks["openai"].return_value.__enter__.return_value

        embedding_client = mocks["embedding"].call_args.kwargs["client"]

        llm_client = mocks["llm"].call_args.kwargs["client"]

        assert embedding_client is client
        assert llm_client is client
        assert embedding_client is llm_client

        mocks["openai"].assert_called_once()


def test_chroma_client_configuration(
    config: AppConfig,
    mocks: dict[str, MagicMock],
) -> None:
    with build_chat_service(config):
        mocks["chroma"].assert_called_once_with(
            path=str(config.chroma_path),
        )


def test_vector_store_configuration(
    config: AppConfig,
    mocks: dict[str, MagicMock],
) -> None:
    with build_chat_service(config):
        mocks["store"].assert_called_once_with(
            client=mocks["chroma"].return_value,
            embedding_model="text-embedding-3-small",
            dimensions=1536,
            collection_name=config.collection_name,
        )


def test_dimensions_are_taken_from_provider(
    config: AppConfig,
    mocks: dict[str, MagicMock],
) -> None:
    mocks["embedding"].return_value.dimensions = 768

    with build_chat_service(config):
        kwargs = mocks["store"].call_args.kwargs

        assert kwargs["dimensions"] == 768


def test_retrieval_service_dependencies(
    config: AppConfig,
    mocks: dict[str, MagicMock],
) -> None:
    with build_chat_service(config):
        mocks["retrieval"].assert_called_once_with(
            provider=mocks["embedding"].return_value,
            store=mocks["store"].return_value,
        )


def test_llm_provider_configuration(
    config: AppConfig,
    mocks: dict[str, MagicMock],
) -> None:
    with build_chat_service(config):
        client = mocks["openai"].return_value.__enter__.return_value

        mocks["llm"].assert_called_once_with(
            client=client,
            model=config.llm_model,
            reasoning_effort=config.reasoning_effort,
            max_output_tokens=config.max_output_tokens,
        )


def test_context_builder_configuration(
    config: AppConfig,
    mocks: dict[str, MagicMock],
) -> None:
    with build_chat_service(config):
        mocks["context"].assert_called_once_with(
            encoding_name=config.context_encoding,
            max_tokens=config.max_context_tokens,
        )


def test_context_builder_encoding_is_independent_of_llm_model(
    config: AppConfig,
    mocks: dict[str, MagicMock],
) -> None:
    mocks["llm"].return_value.model = "resolved-test-model"

    with build_chat_service(config):
        kwargs = mocks["context"].call_args.kwargs

        assert kwargs["encoding_name"] == config.context_encoding
        assert "model" not in kwargs


def test_chat_service_dependencies(
    config: AppConfig,
    mocks: dict[str, MagicMock],
) -> None:
    with build_chat_service(config):
        mocks["chat"].assert_called_once_with(
            retrieval_service=mocks["retrieval"].return_value,
            context_builder=mocks["context"].return_value,
            prompt_builder=mocks["prompt"].return_value,
            llm_provider=mocks["llm"].return_value,
            answer_validator=mocks["validator"].return_value,
            max_distance=config.max_distance,
        )


def test_model_mismatch_rejected(
    mocks: dict[str, MagicMock],
) -> None:
    config = AppConfig(
        embedding_model="unsupported-embedding-model",
    )

    with pytest.raises(ValueError), build_chat_service(config):
        pytest.fail("Bootstrap should reject incompatible model")

    mocks["chroma"].assert_not_called()
    mocks["store"].assert_not_called()
    mocks["chat"].assert_not_called()

    mocks["openai"].return_value.__exit__.assert_called_once()


def test_resources_remain_open_inside_context(
    config: AppConfig,
    mocks: dict[str, MagicMock],
) -> None:
    with build_chat_service(config):
        mocks["openai"].return_value.__exit__.assert_not_called()
        mocks["chroma"].return_value.close.assert_not_called()


def test_resources_closed_after_normal_exit(
    config: AppConfig,
    mocks: dict[str, MagicMock],
) -> None:
    with build_chat_service(config):
        pass

    mocks["chroma"].return_value.close.assert_called_once_with()

    exit_mock = mocks["openai"].return_value.__exit__

    exit_mock.assert_called_once()

    assert exit_mock.call_args.args[-3:] == (
        None,
        None,
        None,
    )


def test_resources_closed_after_runtime_error(
    config: AppConfig,
    mocks: dict[str, MagicMock],
) -> None:
    error = RuntimeError("Unexpected application error")

    with (
        pytest.raises(RuntimeError) as exc_info,
        build_chat_service(config),
    ):
        raise error

    assert exc_info.value is error

    mocks["chroma"].return_value.close.assert_called_once_with()
    mocks["openai"].return_value.__exit__.assert_called_once()


@pytest.mark.parametrize(
    "component",
    [
        "store",
        "retrieval",
        "llm",
        "context",
        "prompt",
        "validator",
        "chat",
    ],
)
def test_resources_closed_after_initialization_failure(
    config: AppConfig,
    mocks: dict[str, MagicMock],
    component: str,
) -> None:
    error = RuntimeError(f"Initialization failed: {component}")

    mocks[component].side_effect = error

    with (
        pytest.raises(RuntimeError) as exc_info,
        build_chat_service(config),
    ):
        pytest.fail("Bootstrap should have failed")

    assert exc_info.value is error

    mocks["chroma"].return_value.close.assert_called_once_with()
    mocks["openai"].return_value.__exit__.assert_called_once()


def test_openai_closed_after_chroma_initialization_failure(
    config: AppConfig,
    mocks: dict[str, MagicMock],
) -> None:
    error = RuntimeError("Chroma initialization failed")

    mocks["chroma"].side_effect = error

    with (
        pytest.raises(RuntimeError) as exc_info,
        build_chat_service(config),
    ):
        pytest.fail("Bootstrap should have failed")

    assert exc_info.value is error

    mocks["openai"].return_value.__exit__.assert_called_once()
    mocks["store"].assert_not_called()
    mocks["chat"].assert_not_called()


def test_openai_closed_after_embedding_initialization_failure(
    config: AppConfig,
    mocks: dict[str, MagicMock],
) -> None:
    error = RuntimeError("Embedding initialization failed")

    mocks["embedding"].side_effect = error

    with (
        pytest.raises(RuntimeError) as exc_info,
        build_chat_service(config),
    ):
        pytest.fail("Bootstrap should have failed")

    assert exc_info.value is error

    mocks["openai"].return_value.__exit__.assert_called_once()
    mocks["chroma"].assert_not_called()
    mocks["chat"].assert_not_called()


def test_openai_initialization_failure(
    config: AppConfig,
    mocks: dict[str, MagicMock],
) -> None:
    error = RuntimeError("OpenAI initialization failed")

    mocks["openai"].side_effect = error

    with (
        pytest.raises(RuntimeError) as exc_info,
        build_chat_service(config),
    ):
        pytest.fail("Bootstrap should have failed")

    assert exc_info.value is error

    mocks["embedding"].assert_not_called()
    mocks["chroma"].assert_not_called()
    mocks["chat"].assert_not_called()


def test_openai_closed_even_if_chroma_close_fails(
    config: AppConfig,
    mocks: dict[str, MagicMock],
) -> None:
    error = RuntimeError("Chroma cleanup failed")

    mocks["chroma"].return_value.close.side_effect = error

    with (
        pytest.raises(RuntimeError) as exc_info,
        build_chat_service(config),
    ):
        pass

    assert exc_info.value is error

    mocks["openai"].return_value.__exit__.assert_called_once()


def test_chroma_without_close_method(
    config: AppConfig,
    mocks: dict[str, MagicMock],
) -> None:
    mocks["chroma"].return_value = object()

    with build_chat_service(config) as service:
        assert service is mocks["chat"].return_value

    mocks["openai"].return_value.__exit__.assert_called_once()


def test_bootstrap_does_not_run_ingestion(
    config: AppConfig,
    mocks: dict[str, MagicMock],
) -> None:
    with build_chat_service(config):
        store = mocks["store"].return_value
        embedding = mocks["embedding"].return_value
        llm = mocks["llm"].return_value

        store.upsert.assert_not_called()
        store.delete_chunks.assert_not_called()

        embedding.embed_text.assert_not_called()
        embedding.embed_texts.assert_not_called()

        llm.generate.assert_not_called()


def test_bootstrap_does_not_require_real_api_key(
    config: AppConfig,
    mocks: dict[str, MagicMock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(
        "OPENAI_API_KEY",
        raising=False,
    )

    with build_chat_service(config):
        mocks["openai"].assert_called_once()

        assert "api_key" not in mocks["openai"].call_args.kwargs


def test_configuration_is_not_mutated(
    config: AppConfig,
    mocks: dict[str, MagicMock],
) -> None:
    original = config.model_dump()

    with build_chat_service(config):
        pass

    assert config.model_dump() == original


def test_bootstrap_with_real_service_components(
    config: AppConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(
        "OPENAI_API_KEY",
        raising=False,
    )

    with (
        patch("supportops.bootstrap.OpenAI") as openai,
        patch("supportops.bootstrap.chromadb.PersistentClient") as chroma,
        patch("supportops.bootstrap.ChromaVectorStore") as store,
        patch("supportops.context.builder.get_encoding"),
    ):
        store.return_value.embedding_model = config.embedding_model
        store.return_value.dimensions = 1536

        with build_chat_service(config) as service:
            assert isinstance(service, ChatService)

            openai.assert_called_once()
            chroma.assert_called_once()

            store.return_value.query.assert_not_called()
            store.return_value.upsert.assert_not_called()

        openai.return_value.__exit__.assert_called_once()
        chroma.return_value.close.assert_called_once()
