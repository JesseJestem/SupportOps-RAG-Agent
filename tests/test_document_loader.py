from pathlib import Path

import pytest

from supportops.ingestion.loader import load_document, load_documents
from supportops.ingestion.models import Document

# Single document loading


def test_load_markdown_document(tmp_path: Path) -> None:
    folder = tmp_path / "account"
    folder.mkdir()

    path = folder / "password_reset.md"
    content = "# Password Reset\n\nReset your password using email."
    path.write_text(content, encoding="utf-8")

    document = load_document(path, tmp_path)

    assert isinstance(document, Document)
    assert document.document_id == "account/password_reset.md"
    assert document.title == "Password Reset"
    assert document.content == content
    assert document.source == "account/password_reset.md"
    assert document.category == "account"
    assert document.file_type == "md"


@pytest.mark.parametrize(
    "filename,expected_type",
    [
        ("example.txt", "txt"),
        ("example.MD", "md"),
    ],
)
def test_supported_file_formats(
    tmp_path: Path,
    filename: str,
    expected_type: str,
) -> None:
    path = tmp_path / filename
    path.write_text("Example content", encoding="utf-8")

    document = load_document(path, tmp_path)

    assert document.file_type == expected_type
    assert document.content == "Example content"


def test_utf8_content(tmp_path: Path) -> None:
    path = tmp_path / "example.md"
    content = "  # 日本語\n\nПример текста. Hello World.\n"
    path.write_text(content, encoding="utf-8")

    document = load_document(path, tmp_path)

    assert document.content == content


# Invalid documents


@pytest.mark.parametrize("content", ["", "   \n\t"])
def test_empty_document(tmp_path: Path, content: str) -> None:
    path = tmp_path / "empty.md"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError):
        load_document(path, tmp_path)


def test_nonexistent_document(tmp_path: Path) -> None:
    path = tmp_path / "missing.md"

    with pytest.raises(FileNotFoundError):
        load_document(path, tmp_path)


def test_directory_instead_of_file(tmp_path: Path) -> None:
    path = tmp_path / "folder"
    path.mkdir()

    with pytest.raises(IsADirectoryError):
        load_document(path, tmp_path)


def test_unsupported_file_format(tmp_path: Path) -> None:
    path = tmp_path / "example.pdf"
    path.write_text("Example content", encoding="utf-8")

    with pytest.raises(ValueError):
        load_document(path, tmp_path)


def test_document_outside_root(tmp_path: Path) -> None:
    root_dir = tmp_path / "knowledge_base"
    root_dir.mkdir()

    path = tmp_path / "outside.md"
    path.write_text("Outside document", encoding="utf-8")

    with pytest.raises(ValueError):
        load_document(path, root_dir)


# Document metadata


def test_root_document_category(tmp_path: Path) -> None:
    path = tmp_path / "overview.md"
    path.write_text("Overview content", encoding="utf-8")

    document = load_document(path, tmp_path)

    assert document.category == "general"
    assert document.source == "overview.md"
    assert document.document_id == "overview.md"


def test_stable_document_id(tmp_path: Path) -> None:
    path = tmp_path / "example.md"
    path.write_text("Example content", encoding="utf-8")

    first_document = load_document(path, tmp_path)
    second_document = load_document(path, tmp_path)

    assert first_document.document_id == second_document.document_id
    assert first_document.source == second_document.source


# Recursive document loading


def test_load_documents_recursively(tmp_path: Path) -> None:
    account = tmp_path / "account" / "security"
    account.mkdir(parents=True)

    billing = tmp_path / "billing"
    billing.mkdir()

    (account / "password.md").write_text("Password information", encoding="utf-8")
    (billing / "refund.txt").write_text("Refund information", encoding="utf-8")
    (tmp_path / "overview.md").write_text("Overview information", encoding="utf-8")

    documents = load_documents(tmp_path)

    assert len(documents) == 3
    assert all(isinstance(document, Document) for document in documents)

    assert {document.document_id for document in documents} == {
        "account/security/password.md",
        "billing/refund.txt",
        "overview.md",
    }

    categories = {document.document_id: document.category for document in documents}

    assert categories["account/security/password.md"] == "account"
    assert categories["billing/refund.txt"] == "billing"
    assert categories["overview.md"] == "general"


def test_ignore_unsupported_files(tmp_path: Path) -> None:
    (tmp_path / "valid.MD").write_text("Valid document", encoding="utf-8")
    (tmp_path / "image.png").write_bytes(b"image")
    (tmp_path / "report.pdf").write_bytes(b"pdf")
    (tmp_path / "settings.json").write_text("{}", encoding="utf-8")
    (tmp_path / "folder.md").mkdir()

    documents = load_documents(tmp_path)

    assert len(documents) == 1
    assert documents[0].source == "valid.MD"
    assert documents[0].file_type == "md"


def test_deterministic_loading_order(tmp_path: Path) -> None:
    filenames = ["zebra.md", "banana.txt", "apple.md"]

    for filename in filenames:
        (tmp_path / filename).write_text("Example content", encoding="utf-8")

    documents = load_documents(tmp_path)

    document_ids = [document.document_id for document in documents]

    assert document_ids == [
        "apple.md",
        "banana.txt",
        "zebra.md",
    ]


def test_empty_directory(tmp_path: Path) -> None:
    documents = load_documents(tmp_path)

    assert documents == []


def test_nonexistent_root_directory(tmp_path: Path) -> None:
    root_dir = tmp_path / "missing"

    with pytest.raises(FileNotFoundError):
        load_documents(root_dir)


def test_file_instead_of_root_directory(tmp_path: Path) -> None:
    path = tmp_path / "example.md"
    path.write_text("Example content", encoding="utf-8")

    with pytest.raises(NotADirectoryError):
        load_documents(path)


# Fail-fast strategy


def test_fail_fast_on_empty_document(tmp_path: Path) -> None:
    (tmp_path / "a_valid.md").write_text("Valid content", encoding="utf-8")
    (tmp_path / "b_empty.md").touch()

    with pytest.raises(ValueError):
        load_documents(tmp_path)


def test_fail_fast_on_invalid_encoding(tmp_path: Path) -> None:
    (tmp_path / "a_valid.md").write_text("Valid content", encoding="utf-8")
    (tmp_path / "b_invalid.md").write_bytes(b"\xff\xfe")

    with pytest.raises(UnicodeDecodeError):
        load_documents(tmp_path)
