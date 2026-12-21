import json
from collections.abc import Callable
from threading import Lock

from supportops.embeddings.exceptions import EmbeddingError
from supportops.llm.models import LLMResult, LLMStatus
from supportops.prompts.models import PromptResult

PASSWORD = "How do I reset my password?"
REFUND = "What is the refund policy?"
TWO_FA = "How do I enable 2FA?"
BOTH = "Explain password reset and refund."
UNKNOWN = "What is the capital of France?"
JAPANESE = "パスワードを忘れました。"
ACCOUNT = "account/password_reset.md"
BILLING = "billing/refund_policy.md"
SECURITY = "account/two_factor_auth.md"


class FakeEmbeddingProvider:
    def __init__(self, error: EmbeddingError | None = None) -> None:
        self.error = error
        self.calls: list[str] = []
        self.batch_calls: list[list[str]] = []
        self._lock = Lock()

    @property
    def model(self) -> str:
        return "test-topics-v1"

    @property
    def dimensions(self) -> int:
        return 3

    def _vector(self, text: str) -> list[float]:
        if self.error is not None:
            raise self.error
        value = text.casefold()
        password = "password" in value or "パスワード" in value
        refund = "refund" in value
        if password and refund:
            return [0.8, 0.6, 0.0]
        if password:
            return [1.0, 0.0, 0.0]
        if refund:
            return [0.0, 1.0, 0.0]
        if "2fa" in value or "two-factor" in value:
            return [0.0, 0.0, 1.0]
        return [-1.0, -1.0, -1.0]

    def embed_text(self, text: str) -> list[float]:
        with self._lock:
            self.calls.append(text)
        return self._vector(text)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        with self._lock:
            self.batch_calls.append(texts.copy())
        return [self._vector(text) for text in texts]


def result(answer: str, status: LLMStatus = "answered") -> LLMResult:
    return LLMResult(answer=answer, status=status, model="gpt-4o-mini", response_id="test-response")


def respond(prompt: PromptResult) -> LLMResult:
    question = json.loads(prompt.user_message)["question"]
    return result(
        {
            PASSWORD: "Reset instructions. [Source 1]",
            REFUND: "Refund instructions. [Source 1]",
            TWO_FA: "2FA instructions. [Source 1]",
            JAPANESE: "再設定の手順です。 [Source 1]",
            BOTH: "Both topics. [Source 1]",
        }[question]
    )


class FakeLLMProvider:
    def __init__(self, behavior: Callable[[PromptResult], LLMResult] = respond) -> None:
        self.behavior = behavior
        self.prompts: list[PromptResult] = []
        self._lock = Lock()

    @property
    def model(self) -> str:
        return "gpt-4o-mini"

    def generate(self, prompt: PromptResult) -> LLMResult:
        with self._lock:
            self.prompts.append(prompt)
        return self.behavior(prompt)
