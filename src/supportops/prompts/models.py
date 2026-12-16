from pydantic import BaseModel, field_validator


class PromptResult(BaseModel):
    developer_message: str
    user_message: str

    @field_validator("developer_message", "user_message")
    @classmethod
    def validate_non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Message cannot be empty")
        return value
