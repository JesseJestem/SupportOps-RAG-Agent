import pytest
import tiktoken

from supportops.ingestion.tokenizer import count_tokens, get_encoding


def test_encoding_selection() -> None:
    assert get_encoding().name == "cl100k_base"
    assert get_encoding("gpt-4o").name == "o200k_base"
    assert count_tokens("hello world") == 2


@pytest.mark.parametrize(
    "text",
    [
        "",
        "こんにちは世界。Привет! Cafe\u0301 🙂",
        "Hello <|endoftext|> world",
    ],
    ids=["empty", "unicode", "special-token-like-text"],
)
def test_count_tokens(text: str) -> None:
    encoding = tiktoken.get_encoding("cl100k_base")
    expected = len(encoding.encode(text, disallowed_special=()))

    assert count_tokens(text) == expected


def test_unknown_model() -> None:
    model = "unknown-test-model"

    with pytest.raises(KeyError):
        get_encoding(model)

    with pytest.raises(KeyError):
        count_tokens("Hello", model=model)
