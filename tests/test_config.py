from pathlib import Path

import pytest
from pydantic import ValidationError

from supportops.config import AppConfig


def test_default_configuration_is_valid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    config = AppConfig()

    assert AppConfig.model_validate(config.model_dump()) == config


def test_configuration_normalizes_strings() -> None:
    config = AppConfig(
        collection_name="  documents  ",
        embedding_model="  embedding-model  ",
        llm_model="  chat-model  ",
        context_encoding="  custom-encoding  ",
    )

    assert config.collection_name == "documents"
    assert config.embedding_model == "embedding-model"
    assert config.llm_model == "chat-model"
    assert config.context_encoding == "custom-encoding"


def test_configuration_resolves_path_without_creating_directory(
    tmp_path: Path,
) -> None:
    path = tmp_path / "database"

    config = AppConfig.model_validate({"chroma_path": str(path)})

    assert config.chroma_path == path
    assert not path.exists()


def test_valid_numeric_boundaries() -> None:
    config = AppConfig(
        max_context_tokens=1,
        max_output_tokens=1,
        max_retries=0,
        timeout=0.1,
    )

    assert config.max_context_tokens == 1
    assert config.max_output_tokens == 1
    assert config.max_retries == 0
    assert config.timeout == 0.1


@pytest.mark.parametrize("distance", [0.0, 2.0])
def test_valid_distance_boundaries(distance: float) -> None:
    assert AppConfig(max_distance=distance).max_distance == distance


@pytest.mark.parametrize(
    "field,value",
    [
        ("collection_name", "   "),
        ("embedding_model", ""),
        ("llm_model", b"model"),
        ("context_encoding", "   "),
        ("max_context_tokens", 0),
        ("max_context_tokens", "100"),
        ("max_output_tokens", 0),
        ("max_output_tokens", True),
        ("max_distance", -0.01),
        ("max_distance", 2.01),
        ("max_distance", float("nan")),
        ("max_distance", "0.5"),
        ("timeout", 0.0),
        ("timeout", float("inf")),
        ("timeout", "30"),
        ("max_retries", -1),
        ("max_retries", True),
        ("reasoning_effort", "high"),
        ("reasoning_effort", "LOW"),
        ("unknown_setting", 123),
    ],
)
def test_invalid_configuration(field: str, value: object) -> None:
    with pytest.raises(ValidationError) as exc_info:
        AppConfig.model_validate({field: value})

    assert exc_info.value.errors()[0]["loc"] == (field,)


@pytest.mark.parametrize("effort", ["none", "low", "medium"])
def test_valid_reasoning_effort(effort: str) -> None:
    config = AppConfig.model_validate({"reasoning_effort": effort})

    assert config.reasoning_effort == effort


def test_configuration_is_immutable() -> None:
    config = AppConfig(max_distance=0.5)

    with pytest.raises(ValidationError):
        config.max_distance = 0.8

    assert config.max_distance == 0.5


def test_configuration_does_not_expose_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "fake-test-api-key")

    config = AppConfig()

    assert "api_key" not in config.model_dump()
    assert "OPENAI_API_KEY" not in config.model_dump()
    assert "fake-test-api-key" not in config.model_dump_json()
