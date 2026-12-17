from typing import Protocol

from supportops.llm.models import LLMResult
from supportops.prompts.models import PromptResult


class LLMProvider(Protocol):
    @property
    def model(self) -> str: ...

    def generate(self, prompt: PromptResult) -> LLMResult: ...
