import os
import re
from pathlib import Path
from typing import Annotated, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    StringConstraints,
    field_validator,
    model_validator,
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
        hide_input_in_errors=True,
    )

    chroma_path: Path = Path(".chroma")
    actions_db_path: Path = Path(".supportops/actions.db")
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
    demo_token: SecretStr | None = Field(
        default=None,
        repr=False,
        exclude=True,
    )
    readonly_token: SecretStr | None = Field(
        default=None,
        repr=False,
        exclude=True,
    )

    @field_validator("demo_token", "readonly_token")
    @classmethod
    def validate_token(
        cls,
        token: SecretStr | None,
    ) -> SecretStr | None:
        if token is None:
            return None

        value = token.get_secret_value()

        if not value.strip():
            return None

        if not re.fullmatch(r"[A-Za-z0-9._~+/-]+=*", value):
            raise ValueError("Invalid demo token format")

        return token

    @model_validator(mode="after")
    def validate_distinct_tokens(self) -> Self:
        if self.demo_token is not None and self.demo_token == self.readonly_token:
            raise ValueError("Demo and read-only tokens must be different")

        return self

    @classmethod
    def from_env(cls) -> Self:
        return cls.model_validate(
            {
                "demo_token": os.getenv("SUPPORTOPS_DEMO_TOKEN"),
                "readonly_token": os.getenv("SUPPORTOPS_READONLY_TOKEN"),
            }
        )
