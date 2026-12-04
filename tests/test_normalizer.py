import pytest

from supportops.ingestion.models import Document
from supportops.ingestion.normalizer import (
    normalize_document,
    normalize_text,
)

# Line endings


@pytest.mark.parametrize(
    "text,expected",
    [
        ("First\r\nSecond\r\nThird", "First\nSecond\nThird"),
        ("First\rSecond\rThird", "First\nSecond\nThird"),
        ("First\nSecond\nThird", "First\nSecond\nThird"),
    ],
    ids=["crlf", "cr", "lf"],
)
def test_normalize_line_endings(
    text: str,
    expected: str,
) -> None:
    assert normalize_text(text) == expected


# Unicode normalization


def test_unicode_nfc_normalization() -> None:
    text = "Cafe\u0301"

    assert normalize_text(text) == "Caf\u00e9"


def test_preserve_compatibility_characters() -> None:
    text = "ＡＢＣ１２３ ① Ⅲ ｶﾀｶﾅ"

    assert normalize_text(text) == text


# Whitespace and Markdown preservation


def test_remove_outer_blank_lines() -> None:
    text = "\r\n  \r\n\t\r\n# Refund\r\n\r\nRefund policy.\r\n  \r\n"

    expected = "# Refund\n\nRefund policy."

    assert normalize_text(text) == expected


def test_preserve_markdown() -> None:
    text = (
        "# Refund Policy\n\n"
        "## Requirements\n\n"
        "- First payment\n"
        "- Within 14 days\n\n"
        "**Important:** Contact support.\n\n"
        "```python\n"
        "print('Hello')\n"
        "```"
    )

    assert normalize_text(text) == text


def test_preserve_significant_whitespace() -> None:
    text = "\n    First line  \n\tSecond line\n  \n    Third line  \n\n"

    expected = "    First line  \n\tSecond line\n  \n    Third line  "

    assert normalize_text(text) == expected


# Invalid input


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   \r\n\t\n  ",
    ],
    ids=["empty", "whitespace-only"],
)
def test_reject_empty_text(text: str) -> None:
    with pytest.raises(ValueError):
        normalize_text(text)


# Idempotency


def test_normalization_is_idempotent() -> None:
    text = "\r\n\r\n# Cafe\u0301\r\n\r\nContent.\r\n\r\n"

    first = normalize_text(text)
    second = normalize_text(first)

    assert first == "# Caf\u00e9\n\nContent."
    assert first == second


# Document fixture


@pytest.fixture
def document() -> Document:
    return Document(
        document_id="billing/refund.md",
        title="Refund Policy",
        content="\r\n\r\n# Refund\r\n\r\nRefund within 14 days.\r\n",
        source="billing/refund.md",
        category="billing",
        file_type="md",
    )


# Document normalization


def test_normalize_document_content(document: Document) -> None:
    normalized = normalize_document(document)

    assert isinstance(normalized, Document)
    assert normalized.content == "# Refund\n\nRefund within 14 days."


def test_preserve_document_metadata(document: Document) -> None:
    normalized = normalize_document(document)

    assert normalized.model_dump(exclude={"content"}) == (document.model_dump(exclude={"content"}))


def test_normalize_document_does_not_mutate_original(
    document: Document,
) -> None:
    original_data = document.model_dump()

    normalized = normalize_document(document)

    assert normalized is not document
    assert document.model_dump() == original_data
