from collections.abc import Iterator
from contextlib import nullcontext
from pathlib import Path

import chromadb
import pytest
from chromadb.config import Settings
from fastapi import FastAPI
from fastapi.testclient import TestClient

from supportops.answers.validator import AnswerValidator
from supportops.config import AppConfig
from supportops.context.builder import ContextBuilder
from supportops.ingestion.models import Chunk
from supportops.main import create_app
from supportops.prompts.builder import PromptBuilder
from supportops.services.chat import ChatService
from supportops.services.retrieval import RetrievalService
from supportops.storage.chroma_store import ChromaVectorStore

from .fakes import ACCOUNT, BILLING, SECURITY, FakeEmbeddingProvider, FakeLLMProvider


@pytest.fixture(autouse=True)
def no_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


@pytest.fixture
def embedding_provider() -> FakeEmbeddingProvider:
    return FakeEmbeddingProvider()


@pytest.fixture
def llm_provider() -> FakeLLMProvider:
    return FakeLLMProvider()


@pytest.fixture
def chroma_store(
    tmp_path: Path, embedding_provider: FakeEmbeddingProvider
) -> Iterator[ChromaVectorStore]:
    client = chromadb.PersistentClient(
        path=str(tmp_path / "chroma"), settings=Settings(anonymized_telemetry=False)
    )
    try:
        yield ChromaVectorStore(
            client=client,
            embedding_model=embedding_provider.model,
            dimensions=embedding_provider.dimensions,
            collection_name="test_supportops",
        )
    finally:
        close = getattr(client, "close", None)
        if callable(close):
            close()


@pytest.fixture
def sample_chunks() -> list[Chunk]:
    rows = [
        (ACCOUNT, "Password reset", "Select Forgot Password. " + "Check the email link. " * 35),
        (BILLING, "Refunds", "Request a refund within 14 days."),
        (SECURITY, "Security", "Enable 2FA in Security settings."),
    ]
    return [
        Chunk(
            chunk_id=f"{source}::0",
            document_id=source,
            source=source,
            title=title,
            category=source.split("/")[0],
            file_type="md",
            content=content,
            chunk_index=0,
            start_char=0,
            end_char=len(content),
        )
        for source, title, content in rows
    ]


@pytest.fixture
def seeded_store(
    chroma_store: ChromaVectorStore,
    sample_chunks: list[Chunk],
    embedding_provider: FakeEmbeddingProvider,
) -> ChromaVectorStore:
    vectors = embedding_provider.embed_texts([chunk.content for chunk in sample_chunks])
    chroma_store.upsert(sample_chunks, vectors)
    assert chroma_store.count() == 3
    return chroma_store


@pytest.fixture
def budget() -> int:
    return 2000


@pytest.fixture
def rag_service(
    embedding_provider: FakeEmbeddingProvider,
    seeded_store: ChromaVectorStore,
    llm_provider: FakeLLMProvider,
    budget: int,
) -> ChatService:
    return ChatService(
        retrieval_service=RetrievalService(provider=embedding_provider, store=seeded_store),
        context_builder=ContextBuilder(
            encoding_name="o200k_base",
            max_tokens=budget,
        ),
        prompt_builder=PromptBuilder(),
        llm_provider=llm_provider,
        answer_validator=AnswerValidator(),
        max_distance=0.6,
    )


@pytest.fixture
def rag_app(rag_service: ChatService) -> FastAPI:
    def factory(config: AppConfig) -> nullcontext[ChatService]:
        return nullcontext(rag_service)

    return create_app(service_factory=factory)


@pytest.fixture
def rag_client(rag_app: FastAPI) -> Iterator[TestClient]:
    with TestClient(rag_app) as client:
        yield client
