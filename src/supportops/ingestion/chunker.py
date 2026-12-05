from supportops.ingestion.models import Chunk, Document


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
