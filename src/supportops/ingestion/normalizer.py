import unicodedata

from supportops.ingestion.models import Document


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    text = unicodedata.normalize("NFC", text)

    lines = text.split("\n")

    start = 0
    end = len(lines)

    while start < end and not lines[start].strip():
        start += 1

    while end > start and not lines[end - 1].strip():
        end -= 1

    if start == end:
        raise ValueError("Text cannot be empty")

    n_text = "\n".join(lines)

    return n_text


def normalize_document(document: Document) -> Document:
    data = document.model_dump()
    data["content"] = normalize_text(document.content)

    return Document.model_validate(data)
