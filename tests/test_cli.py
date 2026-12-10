from unittest.mock import patch

import pytest

from supportops.cli import main
from supportops.ingestion.models import IngestionResult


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
        ["--max-tokens", "0"],
        ["--chunk-size", "0"],
        ["--chunk-overlap", "1000"],
        ["--batch-size", "33"],
        ["--batch-size", "invalid"],
    ],
)
def test_invalid_cli_arguments(
    args: list[str],
) -> None:
    with patch("supportops.cli.OpenAI") as client, pytest.raises(SystemExit) as exc_info:
        main(args)

    assert exc_info.value.code == 2

    client.assert_not_called()


def test_successful_cli_execution(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with (
        patch("supportops.cli.OpenAI") as openai_client,
        patch("supportops.cli.OpenAIEmbeddingProvider") as provider,
        patch("supportops.cli.chromadb.PersistentClient") as chroma_client,
        patch("supportops.cli.ChromaVectorStore"),
        patch("supportops.cli.IngestionPipeline") as pipeline,
    ):
        provider.return_value.model = "text-embedding-3-small"
        provider.return_value.dimensions = 1536

        pipeline.return_value.ingest.return_value = IngestionResult(
            documents_processed=6,
            chunks_upserted=28,
            stale_chunks_deleted=0,
            total_chunks=28,
        )

        exit_code = main([])

        openai_client.assert_called_once_with(
            timeout=30.0,
            max_retries=2,
        )

        chroma_client.assert_called_once()
        pipeline.return_value.ingest.assert_called_once()

        openai_client.return_value.__exit__.assert_called_once()

    output = capsys.readouterr().out

    assert exit_code == 0
    assert "Ingestion completed successfully" in output
    assert "28" in output


def test_cli_execution_failure(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with patch("supportops.cli.OpenAI") as client:
        client.side_effect = RuntimeError("Test API failure")

        exit_code = main([])

    captured = capsys.readouterr()

    assert exit_code == 1
    assert "failed" in captured.err.lower()
