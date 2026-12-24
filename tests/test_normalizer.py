import pytest

from supportops.ingestion.models import Document
from supportops.ingestion.normalizer import normalize_document, normalize_text


def test_normalize_line_endings_and_outer_blank_lines() -> None:
    text = " \r\n\t\rFirst\r\nSecond\rThird\nFourth\n  \n"

    normalized = normalize_text(text)

    assert normalized == "First\nSecond\nThird\nFourth"
    assert normalize_text(normalized) == normalized


def test_unicode_nfc_normalization() -> None:
    text = "Cafe\u0301 か\u3099 ＡＢＣ１２３ ① Ⅲ ｶﾀｶﾅ"

    assert normalize_text(text) == "Café が ＡＢＣ１２３ ① Ⅲ ｶﾀｶﾅ"


def test_preserve_markdown_and_significant_whitespace() -> None:
    markdown = (
        "    code  \n"
        "  \n"
        "# Refund\n\n"
        "- First  \n"
        "\tSecond  "
    )

    assert normalize_text(f"\n{markdown}\n\n") == markdown


@pytest.mark.parametrize("text", ["", "   \r\n\t\n  "])
def test_reject_empty_text(text: str) -> None:
    with pytest.raises(ValueError):
        normalize_text(text)


def test_normalize_document_preserves_metadata_and_original() -> None:
    document = Document(
        document_id="billing/refund.md",
        title="Refund Policy",
        content="\r\n# Refund\r\n\r\nWithin 14 days.\r\n",
        source="billing/refund.md",
        category="billing",
        file_type="md",
    )
    original = document.model_dump()

    normalized = normalize_document(document)

    assert normalized is not document
    assert document.model_dump() == original
    assert normalized.model_dump() == {
        **original,
        "content": "# Refund\n\nWithin 14 days.",
    }