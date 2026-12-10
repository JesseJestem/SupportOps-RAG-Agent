from supportops.ingestion.models import Chunk, Document
from supportops.ingestion.tokenizer import count_tokens, get_encoding


def _validate_chunk_parameters(
    chunk_size: int,
    chunk_overlap: int,
) -> None:
    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than 0")

    if chunk_overlap < 0:
        raise ValueError("Chunk overlap cannot be negative")

    if chunk_overlap >= chunk_size:
        raise ValueError("Chunk overlap must be smaller than chunk size")


def chunk_document(
    document: Document,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> list[Chunk]:
    _validate_chunk_parameters(chunk_size, chunk_overlap)

    text = document.content
    chunks: list[Chunk] = []

    step = chunk_size - chunk_overlap

    for start in range(0, len(text), step):
        end = min(start + chunk_size, len(text))
        content = text[start:end]
        if content.strip():
            chunk_index = len(chunks)

            chunk = Chunk(
                chunk_id=f"{document.document_id}::{chunk_index}",
                document_id=document.document_id,
                title=document.title,
                source=document.source,
                category=document.category,
                file_type=document.file_type,
                content=content,
                chunk_index=chunk_index,
                start_char=start,
                end_char=end,
            )
            chunks.append(chunk)

        if end == len(text):
            break

    return chunks


def chunk_documents(
    documents: list[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> list[Chunk]:
    _validate_chunk_parameters(chunk_size, chunk_overlap)

    chunks: list[Chunk] = []

    for document in documents:
        chunks.extend(
            chunk_document(
                document,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )

    return chunks


def _validate_token_chunk_parameters(
    max_tokens: int,
    chunk_size: int,
    chunk_overlap: int,
) -> None:
    _validate_chunk_parameters(chunk_size, chunk_overlap)

    if max_tokens <= 0:
        raise ValueError("Max tokens must be greater than 0")


def chunk_document_by_tokens(
    document: Document,
    max_tokens: int = 256,
    chunk_size: int = 1000,
    chunk_overlap: int = 100,
    model: str = "text-embedding-3-small",
) -> list[Chunk]:
    _validate_token_chunk_parameters(max_tokens, chunk_size, chunk_overlap)

    get_encoding(model)

    text = document.content
    chunks: list[Chunk] = []

    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        content = text[start:end]

        while count_tokens(content, model) > max_tokens:
            window_size = end - start

            if window_size <= 1:
                raise ValueError("Single character exceeds token budget")

            new_size = max(1, window_size // 2)
            end = start + new_size
            content = text[start:end]

        if content.strip():
            chunk_index = len(chunks)

            chunk = Chunk(
                chunk_id=f"{document.document_id}::{chunk_index}",
                document_id=document.document_id,
                title=document.title,
                source=document.source,
                category=document.category,
                file_type=document.file_type,
                content=content,
                chunk_index=chunk_index,
                start_char=start,
                end_char=end,
            )

            chunks.append(chunk)

        if end == len(text):
            break

        actual_size = end - start
        actual_overlap = min(chunk_overlap, actual_size // 2)

        step = actual_size - actual_overlap
        start += step

    return chunks


def chunk_documents_by_tokens(
    documents: list[Document],
    max_tokens: int = 256,
    chunk_size: int = 1000,
    chunk_overlap: int = 100,
    model: str = "text-embedding-3-small",
) -> list[Chunk]:
    _validate_token_chunk_parameters(
        max_tokens=max_tokens,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    get_encoding(model)

    chunks: list[Chunk] = []

    for document in documents:
        chunks.extend(
            chunk_document_by_tokens(
                document,
                max_tokens=max_tokens,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                model=model,
            )
        )

    return chunks
