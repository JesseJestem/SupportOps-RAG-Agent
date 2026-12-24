from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from supportops.cli import main
from supportops.ingestion.exceptions import IngestionError
from supportops.ingestion.models import IngestionResult


@pytest.fixture
def ingest() -> Iterator[Mock]:
    with (
        patch("supportops.cli.OpenAI"),
        patch("supportops.cli.chromadb.PersistentClient"),
        patch("supportops.cli.ChromaVectorStore"),
        patch("supportops.cli.IngestionPipeline") as pipeline,
    ):
        yield pipeline.return_value.ingest


def test_cli_help(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with patch("supportops.cli.OpenAI") as client, pytest.raises(SystemExit) as exc_info:
        main(["--help"])

    assert exc_info.value.code == 0
    assert "--root" in capsys.readouterr().out

    client.assert_not_called()


@pytest.mark.parametrize(
    "args",
    [
        ["--chunk-size", "10", "--chunk-overlap", "10"],
        ["--batch-size", "33"],
        ["--batch-size", "invalid"],
    ],
    ids=["invalid-config", "invalid-batch-size", "invalid-type"],
)
def test_invalid_cli_arguments(args: list[str]) -> None:
    with patch("supportops.cli.OpenAI") as client, pytest.raises(SystemExit) as exc_info:
        main(args)

    assert exc_info.value.code == 2
    client.assert_not_called()


def test_successful_cli_execution(
    ingest: Mock,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ingest.return_value = IngestionResult(
        documents_processed=6,
        chunks_upserted=28,
        stale_chunks_deleted=2,
        total_chunks=40,
    )

    root = tmp_path / "custom docs"
    exit_code = main(["--root", str(root)])

    output = capsys.readouterr().out

    assert exit_code == 0
    ingest.assert_called_once_with(root)

    assert "Documents processed: 6" in output
    assert "Chunks upserted: 28" in output
    assert "Stale chunks deleted: 2" in output
    assert "Total indexed chunks: 40" in output


@pytest.mark.parametrize(
    "error,expected",
    [
        (IngestionError("Indexing error"), "Indexing error"),
        (RuntimeError("private details"), "RuntimeError"),
    ],
    ids=["ingestion-error", "unexpected-error"],
)
def test_cli_execution_failure(
    ingest: Mock,
    capsys: pytest.CaptureFixture[str],
    error: Exception,
    expected: str,
) -> None:
    ingest.side_effect = error

    exit_code = main([])

    captured = capsys.readouterr()

    assert exit_code == 1
    assert expected in captured.err
    assert "private details" not in captured.err
    assert "completed successfully" not in captured.out
