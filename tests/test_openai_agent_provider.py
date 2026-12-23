from copy import deepcopy
from typing import cast
from unittest.mock import Mock

import pytest
from openai import OpenAI

from supportops.agents.openai_provider import OpenAIAgentProvider
from supportops.llm.models import ReasoningEffort
from supportops.services.retrieval import RetrievalService
from supportops.tools.calls import search_definition
from supportops.tools.knowledge_search import KnowledgeSearchTool

TEST_MODEL = "test-model"


@pytest.fixture
def client() -> Mock:
    return Mock(spec=OpenAI)


@pytest.fixture
def retrieval() -> Mock:
    return Mock(spec=RetrievalService)


@pytest.fixture
def definition(retrieval: Mock) -> dict[str, object]:
    tool = KnowledgeSearchTool(
        retrieval_service=cast(RetrievalService, retrieval),
    )

    return search_definition(tool)


def test_valid_constructor(
    client: Mock,
    definition: dict[str, object],
    retrieval: Mock,
) -> None:
    provider = OpenAIAgentProvider(
        client=client,
        model=TEST_MODEL,
        reasoning_effort="none",
        tool_definition=definition,
    )

    assert provider._client is client
    assert provider._model == TEST_MODEL
    assert provider._reasoning_effort == "none"
    assert provider._tool_definition == definition
    assert provider._max_output_tokens == 512

    assert client.mock_calls == []
    retrieval.retrieve.assert_not_called()


def test_custom_configuration(
    client: Mock,
    definition: dict[str, object],
) -> None:
    provider = OpenAIAgentProvider(
        client=client,
        model="custom-model",
        reasoning_effort="medium",
        tool_definition=definition,
        max_output_tokens=1024,
    )

    assert provider._model == "custom-model"
    assert provider._reasoning_effort == "medium"
    assert provider._max_output_tokens == 1024
    assert provider._tool_definition == definition

    assert client.mock_calls == []


def test_model_whitespace_normalization(
    client: Mock,
    definition: dict[str, object],
) -> None:
    provider = OpenAIAgentProvider(
        client=client,
        model="  test-model  ",
        reasoning_effort="none",
        tool_definition=definition,
    )

    assert provider._model == TEST_MODEL
    assert client.mock_calls == []


@pytest.mark.parametrize("model", ["", "   ", "\n\t"])
def test_invalid_model_value(
    client: Mock,
    definition: dict[str, object],
    model: str,
) -> None:
    with pytest.raises(ValueError, match="model"):
        OpenAIAgentProvider(
            client=client,
            model=model,
            reasoning_effort="none",
            tool_definition=definition,
        )

    assert client.mock_calls == []


@pytest.mark.parametrize(
    "model",
    [None, 123, True, False, 1.5, [], {}, b"model"],
)
def test_invalid_model_type(
    client: Mock,
    definition: dict[str, object],
    model: object,
) -> None:
    with pytest.raises(TypeError, match="model"):
        OpenAIAgentProvider(
            client=client,
            model=cast(str, model),
            reasoning_effort="none",
            tool_definition=definition,
        )

    assert client.mock_calls == []


@pytest.mark.parametrize("effort", ["none", "low", "medium"])
def test_valid_reasoning_effort(
    client: Mock,
    definition: dict[str, object],
    effort: ReasoningEffort,
) -> None:
    provider = OpenAIAgentProvider(
        client=client,
        model=TEST_MODEL,
        reasoning_effort=effort,
        tool_definition=definition,
    )

    assert provider._reasoning_effort == effort
    assert client.mock_calls == []


@pytest.mark.parametrize(
    "effort",
    ["high", "xhigh", "max", "invalid", "", "   ", "LOW", " low "],
)
def test_invalid_reasoning_effort_value(
    client: Mock,
    definition: dict[str, object],
    effort: str,
) -> None:
    with pytest.raises(ValueError, match="reasoning_effort"):
        OpenAIAgentProvider(
            client=client,
            model=TEST_MODEL,
            reasoning_effort=cast(ReasoningEffort, effort),
            tool_definition=definition,
        )

    assert client.mock_calls == []


@pytest.mark.parametrize(
    "effort",
    [None, 123, True, False, 1.5, [], {}, b"low"],
)
def test_invalid_reasoning_effort_type(
    client: Mock,
    definition: dict[str, object],
    effort: object,
) -> None:
    with pytest.raises(TypeError, match="reasoning_effort"):
        OpenAIAgentProvider(
            client=client,
            model=TEST_MODEL,
            reasoning_effort=cast(ReasoningEffort, effort),
            tool_definition=definition,
        )

    assert client.mock_calls == []


@pytest.mark.parametrize("budget", [1, 512, 1024])
def test_valid_output_budget(
    client: Mock,
    definition: dict[str, object],
    budget: int,
) -> None:
    provider = OpenAIAgentProvider(
        client=client,
        model=TEST_MODEL,
        reasoning_effort="none",
        tool_definition=definition,
        max_output_tokens=budget,
    )

    assert provider._max_output_tokens == budget
    assert client.mock_calls == []


@pytest.mark.parametrize("budget", [0, -1, -100])
def test_invalid_output_budget_value(
    client: Mock,
    definition: dict[str, object],
    budget: int,
) -> None:
    with pytest.raises(ValueError, match="max_output_tokens"):
        OpenAIAgentProvider(
            client=client,
            model=TEST_MODEL,
            reasoning_effort="none",
            tool_definition=definition,
            max_output_tokens=budget,
        )

    assert client.mock_calls == []


@pytest.mark.parametrize(
    "budget",
    [True, False, None, 1.5, "512", [], {}],
)
def test_invalid_output_budget_type(
    client: Mock,
    definition: dict[str, object],
    budget: object,
) -> None:
    with pytest.raises(TypeError, match="max_output_tokens"):
        OpenAIAgentProvider(
            client=client,
            model=TEST_MODEL,
            reasoning_effort="none",
            tool_definition=definition,
            max_output_tokens=cast(int, budget),
        )

    assert client.mock_calls == []


@pytest.mark.parametrize(
    "value",
    [None, "function", [], 123, True, 1.5, ()],
)
def test_invalid_tool_definition_type(
    client: Mock,
    value: object,
) -> None:
    with pytest.raises(TypeError, match="tool_definition"):
        OpenAIAgentProvider(
            client=client,
            model=TEST_MODEL,
            reasoning_effort="none",
            tool_definition=cast(dict[str, object], value),
        )

    assert client.mock_calls == []


@pytest.mark.parametrize(
    "field",
    ["type", "name", "parameters", "strict"],
)
def test_missing_tool_definition_field(
    client: Mock,
    definition: dict[str, object],
    field: str,
) -> None:
    del definition[field]

    expected = TypeError if field == "parameters" else ValueError

    with pytest.raises(expected, match=field):
        OpenAIAgentProvider(
            client=client,
            model=TEST_MODEL,
            reasoning_effort="none",
            tool_definition=definition,
        )

    assert client.mock_calls == []


@pytest.mark.parametrize(
    "value",
    ["FUNCTION", "tool", "function_call", " function ", "", None, 123, True],
)
def test_invalid_tool_type(
    client: Mock,
    definition: dict[str, object],
    value: object,
) -> None:
    definition["type"] = value

    with pytest.raises(ValueError, match="type"):
        OpenAIAgentProvider(
            client=client,
            model=TEST_MODEL,
            reasoning_effort="none",
            tool_definition=definition,
        )

    assert client.mock_calls == []


@pytest.mark.parametrize(
    "value",
    [
        "",
        "   ",
        "\n\t",
        " search",
        "search ",
        " search ",
        "\nsearch",
        "search\t",
        None,
        123,
        True,
        [],
        {},
        b"search",
    ],
)
def test_invalid_tool_name(
    client: Mock,
    definition: dict[str, object],
    value: object,
) -> None:
    definition["name"] = value

    with pytest.raises(ValueError, match="name"):
        OpenAIAgentProvider(
            client=client,
            model=TEST_MODEL,
            reasoning_effort="none",
            tool_definition=definition,
        )

    assert client.mock_calls == []


@pytest.mark.parametrize(
    "value",
    [None, "parameters", [], 123, True, False, 1.5, ()],
)
def test_invalid_tool_parameters(
    client: Mock,
    definition: dict[str, object],
    value: object,
) -> None:
    definition["parameters"] = value

    with pytest.raises(TypeError, match="parameters"):
        OpenAIAgentProvider(
            client=client,
            model=TEST_MODEL,
            reasoning_effort="none",
            tool_definition=definition,
        )

    assert client.mock_calls == []


@pytest.mark.parametrize(
    "value",
    [False, None, 0, 1, 1.0, "true", "True", [], {}, [True]],
)
def test_tool_strict_must_be_boolean_true(
    client: Mock,
    definition: dict[str, object],
    value: object,
) -> None:
    definition["strict"] = value

    with pytest.raises(ValueError, match="strict"):
        OpenAIAgentProvider(
            client=client,
            model=TEST_MODEL,
            reasoning_effort="none",
            tool_definition=definition,
        )

    assert client.mock_calls == []


def test_constructor_does_not_mutate_original_definition(
    client: Mock,
    definition: dict[str, object],
) -> None:
    original = deepcopy(definition)

    OpenAIAgentProvider(
        client=client,
        model=TEST_MODEL,
        reasoning_effort="none",
        tool_definition=definition,
    )

    assert definition == original
    assert client.mock_calls == []


def test_tool_definition_is_deep_copied(
    client: Mock,
    definition: dict[str, object],
) -> None:
    original = deepcopy(definition)

    provider = OpenAIAgentProvider(
        client=client,
        model=TEST_MODEL,
        reasoning_effort="none",
        tool_definition=definition,
    )

    assert provider._tool_definition == original
    assert provider._tool_definition is not definition

    parameters = cast(dict[str, object], definition["parameters"])
    properties = cast(dict[str, object], parameters["properties"])
    required = cast(list[str], parameters["required"])

    definition["name"] = "changed_name"
    definition["strict"] = False
    properties.clear()
    required.clear()

    assert provider._tool_definition == original
    assert client.mock_calls == []


def test_providers_have_independent_tool_definitions(
    client: Mock,
    definition: dict[str, object],
) -> None:
    first = OpenAIAgentProvider(
        client=client,
        model=TEST_MODEL,
        reasoning_effort="none",
        tool_definition=definition,
    )

    second = OpenAIAgentProvider(
        client=client,
        model=TEST_MODEL,
        reasoning_effort="low",
        tool_definition=definition,
    )

    assert first._tool_definition == second._tool_definition
    assert first._tool_definition is not second._tool_definition

    first_parameters = cast(
        dict[str, object],
        first._tool_definition["parameters"],
    )

    second_parameters = cast(
        dict[str, object],
        second._tool_definition["parameters"],
    )

    assert first_parameters is not second_parameters
    assert first_parameters["properties"] is not second_parameters["properties"]

    assert client.mock_calls == []


def test_constructor_has_no_conversation_state(
    client: Mock,
    definition: dict[str, object],
) -> None:
    provider = OpenAIAgentProvider(
        client=client,
        model=TEST_MODEL,
        reasoning_effort="none",
        tool_definition=definition,
    )

    forbidden_attributes = {
        "_history",
        "_current_user",
        "_current_request",
        "_previous_response",
        "_tool_results",
    }

    assert forbidden_attributes.isdisjoint(vars(provider))
    assert client.mock_calls == []
