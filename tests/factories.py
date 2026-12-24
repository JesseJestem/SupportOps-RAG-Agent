from supportops.ingestion.models import Chunk, Document
from supportops.llm.models import LLMResult, LLMStatus
from supportops.storage.models import SearchHit


def make_document(
    content: str,
    document_id: str = "billing/refund.md",
    *,
    title: str = "Refund Policy",
    category: str = "billing",
) -> Document:
    return Document(
        document_id=document_id,
        title=title,
        source=document_id,
        category=category,
        file_type="md",
        content=content,
    )


def make_chunk(
    content: str = "Refund policy",
    *,
    source: str = "billing/refund.md",
    title: str = "Test document",
    category: str | None = None,
    chunk_index: int = 0,
    start_char: int = 0,
) -> Chunk:
    if category is None:
        category = source.split("/", 1)[0] if "/" in source else "general"

    return Chunk(
        chunk_id=f"{source}::{chunk_index}",
        document_id=source,
        title=title,
        source=source,
        category=category,
        file_type="md",
        content=content,
        chunk_index=chunk_index,
        start_char=start_char,
        end_char=start_char + len(content),
    )


def make_hit(
    content: str | None = None,
    *,
    source: str = "account/password.md",
    distance: float = 0.1,
    title: str | None = None,
    category: str | None = None,
    chunk_index: int = 0,
    start_char: int = 0,
) -> SearchHit:
    chunk = make_chunk(
        content=f"Content of {source}" if content is None else content,
        source=source,
        title=source if title is None else title,
        category=category,
        chunk_index=chunk_index,
        start_char=start_char,
    )
    return SearchHit(chunk=chunk, distance=distance)


def make_llm_result(
    answer: str = "Reset your password. [Source 1]",
    status: LLMStatus = "answered",
    *,
    response_id: str = "resp_test",
) -> LLMResult:
    return LLMResult(
        answer=answer,
        status=status,
        model="test-model",
        response_id=response_id,
    )
