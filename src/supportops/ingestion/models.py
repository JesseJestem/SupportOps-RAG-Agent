from typing import Annotated, Literal

from pydantic import BaseModel, StringConstraints, field_validator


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
