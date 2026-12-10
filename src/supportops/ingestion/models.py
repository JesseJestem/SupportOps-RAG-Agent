from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)


class Document(BaseModel):
    document_id: Annotated[str, StringConstraints(min_length=1)]
    title: Annotated[str, StringConstraints(min_length=1, strip_whitespace=True)]
    category: Annotated[str, StringConstraints(min_length=1, strip_whitespace=True)]
    file_type: Literal["md", "txt"]
    source: Annotated[str, StringConstraints(min_length=1)]
    content: str

    @field_validator("content")
    @classmethod
    def content_validator(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Content cannot be empty")
        return value


class Chunk(BaseModel):
    chunk_id: Annotated[str, StringConstraints(min_length=1)]
    document_id: Annotated[str, StringConstraints(min_length=1)]
    title: Annotated[str, StringConstraints(min_length=1, strip_whitespace=True)]
    source: Annotated[str, StringConstraints(min_length=1)]
    category: Annotated[str, StringConstraints(min_length=1, strip_whitespace=True)]
    file_type: Literal["md", "txt"]
    content: str

    chunk_index: int = Field(ge=0, strict=True)
    start_char: int = Field(ge=0, strict=True)
    end_char: int = Field(ge=0, strict=True)

    @field_validator("chunk_id", "document_id", "source", "content")
    @classmethod
    def validate_non_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Value cannot be empty or whitespace-only")
        return value

    @model_validator(mode="after")
    def validate_offsets(self) -> Self:
        if self.end_char <= self.start_char:
            raise ValueError("end_char must be greater than start_char")

        if len(self.content) != self.end_char - self.start_char:
            raise ValueError("Content length must match character offsets")

        return self


class IngestionConfig(BaseModel):
    max_tokens: int = Field(default=256, ge=1, le=8191, strict=True)
    chunk_size: int = Field(default=1000, gt=0, strict=True)
    chunk_overlap: int = Field(default=100, ge=0, strict=True)

    @model_validator(mode="after")
    def validate_overlap(self) -> Self:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


class IngestionResult(BaseModel):
    documents_processed: int = Field(ge=0, strict=True)
    chunks_upserted: int = Field(ge=0, strict=True)
    stale_chunks_deleted: int = Field(ge=0, strict=True)
    total_chunks: int = Field(ge=0, strict=True)
