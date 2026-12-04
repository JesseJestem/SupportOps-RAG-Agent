import unicodedata

from supportops.ingestion.models import Document


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    text = unicodedata.normalize("NFC", text)

    lines = text.split("\n")

    while lines and not lines[0].strip():
        lines.pop(0)

    while lines and not lines[-1].strip():
        lines.pop()

    if not lines:
        raise ValueError("Text cannot be empty")

    n_text = "\n".join(lines)

    return n_text


def normalize_document(document: Document) -> Document:
    data = document.model_dump()
    data["content"] = normalize_text(document.content)

    return Document.model_validate(data)
