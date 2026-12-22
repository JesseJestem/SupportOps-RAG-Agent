from pathlib import Path

import pytest
from pydantic import ValidationError

from supportops.config import AppConfig


def test_default_configuration() -> None:
    config = AppConfig()

    assert config.chroma_path == Path(".chroma")
    assert config.collection_name == "supportops_knowledge_base"

    assert config.embedding_model == "text-embedding-3-small"
    assert config.llm_model == "gpt-6-luna"
    assert config.reasoning_effort == "none"
    assert config.context_encoding == "o200k_base"

    assert config.max_context_tokens == 2000
    assert config.max_output_tokens == 512

    assert config.max_distance == 0.6
    assert config.timeout == 30.0
    assert config.max_retries == 2


def test_custom_configuration(tmp_path: Path) -> None:
    config = AppConfig(
        chroma_path=tmp_path / "database",
        collection_name="test_collection",
        embedding_model="custom-embedding-model",
        llm_model="custom-llm-model",
        reasoning_effort="low",
        context_encoding="cl100k_base",
        max_context_tokens=4000,
        max_output_tokens=1024,
        max_distance=0.7,
        timeout=60.0,
        max_retries=5,
    )

    assert config.chroma_path == tmp_path / "database"
    assert config.collection_name == "test_collection"

    assert config.embedding_model == "custom-embedding-model"
    assert config.llm_model == "custom-llm-model"
    assert config.reasoning_effort == "low"
    assert config.context_encoding == "cl100k_base"

    assert config.max_context_tokens == 4000
    assert config.max_output_tokens == 1024

    assert config.max_distance == 0.7
    assert config.timeout == 60.0
    assert config.max_retries == 5


def test_string_path_is_converted_to_path() -> None:
    config = AppConfig.model_validate(
        {
            "chroma_path": "data/vector_database",
        }
    )

    assert isinstance(config.chroma_path, Path)
    assert config.chroma_path == Path("data/vector_database")


def test_configuration_does_not_create_directory(
    tmp_path: Path,
) -> None:
    database_path = tmp_path / "nonexistent_database"

    assert not database_path.exists()

    config = AppConfig(
        chroma_path=database_path,
    )

    assert config.chroma_path == database_path
    assert not database_path.exists()


def test_string_whitespace_normalization() -> None:
    config = AppConfig(
        collection_name="  test_collection  ",
        embedding_model="  text-embedding-3-small  ",
        llm_model="  gpt-4o-mini  ",
    )

    assert config.collection_name == "test_collection"
    assert config.embedding_model == "text-embedding-3-small"
    assert config.llm_model == "gpt-4o-mini"


@pytest.mark.parametrize(
    "field",
    [
        "collection_name",
        "embedding_model",
        "llm_model",
    ],
)
@pytest.mark.parametrize(
    "value",
    [
        "",
        "   ",
        "\n\t",
        None,
        123,
        True,
        [],
        b"model",
    ],
)
def test_invalid_string_configuration(
    field: str,
    value: object,
) -> None:
    with pytest.raises(ValidationError) as exc_info:
        AppConfig.model_validate(
            {
                field: value,
            }
        )

    assert exc_info.value.errors()[0]["loc"] == (field,)


@pytest.mark.parametrize(
    "field",
    [
        "max_context_tokens",
        "max_output_tokens",
    ],
)
@pytest.mark.parametrize(
    "value",
    [
        0,
        -1,
        -100,
        True,
        False,
        1.5,
        "100",
        None,
    ],
)
def test_invalid_token_limits(
    field: str,
    value: object,
) -> None:
    with pytest.raises(ValidationError) as exc_info:
        AppConfig.model_validate(
            {
                field: value,
            }
        )

    assert exc_info.value.errors()[0]["loc"] == (field,)


def test_minimum_token_limits() -> None:
    config = AppConfig(
        max_context_tokens=1,
        max_output_tokens=1,
    )

    assert config.max_context_tokens == 1
    assert config.max_output_tokens == 1


@pytest.mark.parametrize(
    "value",
    [
        -0.01,
        -1.0,
        2.01,
        3.0,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
        "0.4",
        None,
    ],
)
def test_invalid_max_distance(
    value: object,
) -> None:
    with pytest.raises(ValidationError) as exc_info:
        AppConfig.model_validate(
            {
                "max_distance": value,
            }
        )

    assert exc_info.value.errors()[0]["loc"] == ("max_distance",)


@pytest.mark.parametrize(
    "value",
    [
        0.0,
        0.1,
        0.4,
        1.0,
        1.99,
        2.0,
    ],
)
def test_valid_max_distance(
    value: float,
) -> None:
    config = AppConfig(
        max_distance=value,
    )

    assert config.max_distance == value


@pytest.mark.parametrize(
    "value",
    [
        0.0,
        -1.0,
        -0.01,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
        "30",
        None,
    ],
)
def test_invalid_timeout(
    value: object,
) -> None:
    with pytest.raises(ValidationError) as exc_info:
        AppConfig.model_validate(
            {
                "timeout": value,
            }
        )

    assert exc_info.value.errors()[0]["loc"] == ("timeout",)


@pytest.mark.parametrize(
    "value",
    [
        0.1,
        1.0,
        30.0,
        60.5,
        120.0,
    ],
)
def test_valid_timeout(
    value: float,
) -> None:
    config = AppConfig(
        timeout=value,
    )

    assert config.timeout == value


@pytest.mark.parametrize(
    "value",
    [
        -1,
        -10,
        True,
        False,
        1.5,
        "2",
        None,
    ],
)
def test_invalid_max_retries(
    value: object,
) -> None:
    with pytest.raises(ValidationError) as exc_info:
        AppConfig.model_validate(
            {
                "max_retries": value,
            }
        )

    assert exc_info.value.errors()[0]["loc"] == ("max_retries",)


@pytest.mark.parametrize(
    "value",
    [0, 1, 2, 5],
)
def test_valid_max_retries(
    value: int,
) -> None:
    config = AppConfig(
        max_retries=value,
    )

    assert config.max_retries == value


def test_unknown_configuration_field_rejected() -> None:
    with pytest.raises(ValidationError) as exc_info:
        AppConfig.model_validate(
            {
                "max_distanse": 0.5,
            }
        )

    assert exc_info.value.errors()[0]["type"] == "extra_forbidden"


def test_configuration_is_frozen() -> None:
    config = AppConfig()

    with pytest.raises(ValidationError) as exc_info:
        config.max_distance = 0.8

    assert exc_info.value.errors()[0]["type"] == "frozen_instance"
    assert config.max_distance == 0.6


def test_configuration_does_not_require_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(
        "OPENAI_API_KEY",
        raising=False,
    )

    config = AppConfig()

    assert config.llm_model == "gpt-6-luna"
    assert config.reasoning_effort == "none"


def test_api_key_is_not_part_of_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "OPENAI_API_KEY",
        "fake-test-api-key",
    )

    config = AppConfig()

    assert "api_key" not in config.model_dump()
    assert "OPENAI_API_KEY" not in config.model_dump()
    assert "fake-test-api-key" not in config.model_dump_json()


def test_configuration_round_trip() -> None:
    original = AppConfig(
        max_distance=0.6,
        max_context_tokens=3000,
        timeout=45.0,
    )

    restored = AppConfig.model_validate_json(original.model_dump_json())

    assert restored == original


def test_configuration_instances_are_independent() -> None:
    first = AppConfig(
        max_distance=0.2,
    )

    second = AppConfig(
        max_distance=0.8,
    )

    assert first.max_distance == 0.2
    assert second.max_distance == 0.8
    assert first is not second


def test_default_context_encoding() -> None:
    config = AppConfig()

    assert config.context_encoding == "o200k_base"


def test_custom_context_encoding() -> None:
    config = AppConfig(
        context_encoding="cl100k_base",
    )

    assert config.context_encoding == "cl100k_base"


def test_context_encoding_whitespace_normalization() -> None:
    config = AppConfig(
        context_encoding="  o200k_base  ",
    )

    assert config.context_encoding == "o200k_base"


@pytest.mark.parametrize(
    "value",
    ["", "   ", "\n\t", None, 123, True, b"o200k_base"],
)
def test_invalid_context_encoding(value: object) -> None:
    with pytest.raises(ValidationError) as exc_info:
        AppConfig.model_validate(
            {"context_encoding": value},
        )

    assert exc_info.value.errors()[0]["loc"] == ("context_encoding",)


def test_config_accepts_unknown_context_encoding() -> None:
    config = AppConfig(
        context_encoding="unknown-test-encoding",
    )

    assert config.context_encoding == "unknown-test-encoding"


@pytest.mark.parametrize(
    "reasoning_effort",
    ["none", "low", "medium"],
)
def test_valid_reasoning_effort(
    reasoning_effort: str,
) -> None:
    config = AppConfig.model_validate(
        {"reasoning_effort": reasoning_effort},
    )

    assert config.reasoning_effort == reasoning_effort


@pytest.mark.parametrize(
    "reasoning_effort",
    [
        "high",
        "xhigh",
        "max",
        "invalid",
        "",
        "   ",
        "LOW",
        " low ",
        None,
        123,
        True,
        False,
        1.5,
        [],
        {},
    ],
)
def test_invalid_reasoning_effort(
    reasoning_effort: object,
) -> None:
    with pytest.raises(ValidationError) as exc_info:
        AppConfig.model_validate(
            {"reasoning_effort": reasoning_effort},
        )

    error = exc_info.value.errors()[0]

    assert error["loc"] == ("reasoning_effort",)
    assert error["type"] == "literal_error"
