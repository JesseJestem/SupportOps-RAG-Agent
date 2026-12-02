from pathlib import Path
from typing import Literal

from supportops.ingestion.models import Document


def load_document(path: Path, root_dir: Path) -> Document:
    path = path.resolve()
    root_dir = root_dir.resolve()

    # Validate file
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if path.is_dir():
        raise IsADirectoryError(f"Path is a directory: {path}")

    if not path.is_file():
        raise ValueError(f"Path is not a regular file: {path}")

    # Validate file location
    relative_path = path.relative_to(root_dir)

    # Validate file format
    suffix = path.suffix.lower()
    file_type: Literal["md", "txt"]

    if suffix == ".md":
        file_type = "md"
    elif suffix == ".txt":
        file_type = "txt"
    else:
        raise ValueError(f"Unsupported file format: {path}")

    # Read file content
    content = path.read_text(encoding="utf-8")

    # Extract metadata
    title = path.stem.replace("_", " ").title()
    source = relative_path.as_posix()
    document_id = source

    if len(relative_path.parts) > 1:
        category = relative_path.parts[0]
    else:
        category = "general"

    # Create document
    return Document(
        document_id=document_id,
        title=title,
        content=content,
        source=source,
        category=category,
        file_type=file_type,
    )


def load_documents(root_dir: Path) -> list[Document]:
    root_dir = root_dir.resolve()

    if not root_dir.exists():
        raise FileNotFoundError(f"Directory not found: {root_dir}")

    if not root_dir.is_dir():
        raise NotADirectoryError(f"Path is not a directory: {root_dir}")

    documents: list[Document] = []

    paths = sorted(
        root_dir.rglob("*"),
        key=lambda path: path.relative_to(root_dir).as_posix(),
    )

    for path in paths:
        if not path.is_file():
            continue

        if path.suffix.lower() not in {".md", ".txt"}:
            continue

        document = load_document(path, root_dir)
        documents.append(document)

    return documents
