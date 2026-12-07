import pytest
import tiktoken

from supportops.ingestion.tokenizer import (
    count_tokens,
    get_encoding,
)


def test_known_english_text() -> None:
    encoding = get_encoding()

    assert isinstance(encoding, tiktoken.Encoding)
    assert encoding.name == "cl100k_base"
    assert count_tokens("hello world") == 2

    assert get_encoding("gpt-4o").name == "o200k_base"


def test_empty_text() -> None:
    assert count_tokens("") == 0


def test_unicode_text() -> None:
    text = "こんにちは世界。Привет! Cafe\u0301 🙂"
    encoding = tiktoken.get_encoding("cl100k_base")

    expected = len(encoding.encode_ordinary(text))

    assert count_tokens(text) == expected


def test_special_token_like_text() -> None:
    text = "Hello <|endoftext|> world"
    encoding = tiktoken.get_encoding("cl100k_base")

    expected = len(encoding.encode_ordinary(text))

    assert count_tokens(text) == expected


def test_unknown_model() -> None:
    model = "unknown-test-model"

    with pytest.raises(KeyError):
        get_encoding(model)

    with pytest.raises(KeyError):
        count_tokens("Hello", model=model)
