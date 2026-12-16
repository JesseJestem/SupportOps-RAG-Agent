from typing import Self

from pydantic import BaseModel, Field, model_validator

from supportops.storage.models import SearchHit


class ContextResult(BaseModel):
    text: str
    selected_hits: list[SearchHit]
    token_count: int = Field(strict=True, ge=0)

    @model_validator(mode="after")
    def validate_consistency(self) -> Self:
        if not self.selected_hits:
            if self.token_count != 0:
                raise ValueError("Token count must be zero when no hits are selected")
            if self.text:
                raise ValueError("Text must be empty when no hits are selected")

        else:
            if self.token_count == 0:
                raise ValueError("Token count must be positive when hits are selected")
            if not self.text.strip():
                raise ValueError("Text must not be empty when hits are selected")

        return self
