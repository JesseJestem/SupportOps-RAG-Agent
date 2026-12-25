from typing import Annotated

from pydantic import BaseModel, ConfigDict, StringConstraints, field_validator

from supportops.storage.models import SearchHit

SearchQuery = Annotated[
    str,
    StringConstraints(
        strict=True,
        strip_whitespace=True,
        min_length=1,
        max_length=2000,
    ),
]

TicketTitle = Annotated[
    str,
    StringConstraints(
        strict=True,
        strip_whitespace=True,
        min_length=1,
        max_length=150,
    ),
]

TicketDescription = Annotated[
    str,
    StringConstraints(
        strict=True,
        strip_whitespace=True,
        min_length=1,
        max_length=2000,
    ),
]


class ToolCall(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    call_id: str
    name: str
    arguments: str

    @field_validator("call_id", "name")
    @classmethod
    def validate_identifier(cls, value: str) -> str:
        if not value or value != value.strip():
            raise ValueError("Identifier must be nonempty and have no surrounding whitespace")

        return value

    @field_validator("arguments")
    @classmethod
    def validate_arguments(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Arguments must not be blank")

        return value


class KnowledgeSearchArgs(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    query: SearchQuery


class KnowledgeSearchResult(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    query: SearchQuery
    hits: list[SearchHit]


class CreateSupportTicketArgs(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
    )

    title: TicketTitle
    description: TicketDescription
