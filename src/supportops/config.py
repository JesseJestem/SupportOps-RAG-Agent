from pathlib import Path
from typing import Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
)

from supportops.llm.models import ReasoningEffort

NonEmptyStr = Annotated[
    str,
    StringConstraints(
        strict=True,
        strip_whitespace=True,
        min_length=1,
    ),
]


class AppConfig(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    chroma_path: Path = Path(".chroma")
    collection_name: NonEmptyStr = "supportops_knowledge_base"

    embedding_model: NonEmptyStr = "text-embedding-3-small"
    llm_model: NonEmptyStr = "gpt-6-luna"
    reasoning_effort: ReasoningEffort = "none"
    context_encoding: NonEmptyStr = "o200k_base"

    max_context_tokens: int = Field(
        default=2000,
        strict=True,
        gt=0,
    )
    max_output_tokens: int = Field(
        default=512,
        strict=True,
        gt=0,
    )
    max_distance: float = Field(
        default=0.6,
        strict=True,
        ge=0,
        le=2,
        allow_inf_nan=False,
    )
    timeout: float = Field(
        default=30.0,
        strict=True,
        gt=0,
        allow_inf_nan=False,
    )
    max_retries: int = Field(
        default=2,
        strict=True,
        ge=0,
    )
