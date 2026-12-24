from pathlib import Path
from unittest.mock import patch

import pytest

from supportops.ingestion.loader import load_document, load_documents


def test_load_document_preserves_content_and_metadata(tmp_path: Path) -> None:
    path = tmp_path / "password_reset.MD"
    content = "# 日本語\n\nВідновлення пароля.\n"
    path.write_text(content, encoding="utf-8")

    document = load_document(path, tmp_path)

    assert document.document_id == document.source == "password_reset.MD"
    assert document.title == "Password Reset"
    assert document.category == "general"
    assert document.file_type == "md"
    assert document.content == content


def test_recursive_loading_filters_and_orders_documents(tmp_path: Path) -> None:
    folder = tmp_path / "account" / "security"
    folder.mkdir(parents=True)

    (tmp_path / "overview.MD").write_text("Overview", encoding="utf-8")
    (folder / "password.txt").write_text("Password reset", encoding="utf-8")
    (tmp_path / "billing.md").write_text("Billing", encoding="utf-8")

    (tmp_path / "report.pdf").write_bytes(b"pdf")
    (tmp_path / "folder.md").mkdir()

    documents = load_documents(tmp_path)

    assert [
        (doc.document_id, doc.category, doc.file_type)
        for doc in documents
    ] == [
        ("account/security/password.txt", "account", "txt"),
        ("billing.md", "general", "md"),
        ("overview.MD", "general", "md"),
    ]

    assert documents[0].source == "account/security/password.txt"


def test_missing_document(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_document(tmp_path / "missing.md", tmp_path)


def test_directory_instead_of_document(tmp_path: Path) -> None:
    with pytest.raises(IsADirectoryError):
        load_document(tmp_path, tmp_path)


def test_unsupported_file_format(tmp_path: Path) -> None:
    path = tmp_path / "document.pdf"
    path.write_text("Valid content", encoding="utf-8")

    with pytest.raises(ValueError):
        load_document(path, tmp_path)


def test_document_outside_root(tmp_path: Path) -> None:
    root = tmp_path / "knowledge_base"
    root.mkdir()

    outside = tmp_path / "outside.md"
    outside.write_text("Outside content", encoding="utf-8")

    with pytest.raises(ValueError):
        load_document(outside, root)


def test_empty_directory(tmp_path: Path) -> None:
    assert load_documents(tmp_path) == []


def test_missing_root_directory(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path / "missing")


def test_file_instead_of_root_directory(tmp_path: Path) -> None:
    path = tmp_path / "document.md"
    path.touch()

    with pytest.raises(NotADirectoryError):
        load_documents(path)


@pytest.mark.parametrize(
    "content,expected_error",
    [
        (b"  \n\t", ValueError),
        (b"\xff\xfe", UnicodeDecodeError),
    ],
    ids=["blank-document", "invalid-utf8"],
)
def test_loading_stops_on_first_invalid_document(
    tmp_path: Path,
    content: bytes,
    expected_error: type[Exception],
) -> None:
    (tmp_path / "a_invalid.md").write_bytes(content)
    (tmp_path / "b_valid.md").write_text("Valid content", encoding="utf-8")

    with patch(
        "supportops.ingestion.loader.load_document",
        wraps=load_document,
    ) as loader:
        with pytest.raises(expected_error):
            load_documents(tmp_path)

        loader.assert_called_once()