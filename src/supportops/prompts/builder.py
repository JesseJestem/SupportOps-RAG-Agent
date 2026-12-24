import json

from supportops.context.models import ContextResult
from supportops.prompts.instructions import (
    SUPPORT_AGENT_INSTRUCTIONS,
    SUPPORT_ASSISTANT_INSTRUCTIONS,
)
from supportops.prompts.models import PromptResult


class PromptBuilder:
    @staticmethod
    def _normalize_query(query: str) -> str:
        if not isinstance(query, str):
            raise TypeError("Query must be a string")

        normalized_query = query.strip()

        if not 1 <= len(normalized_query) <= 2000:
            raise ValueError("Query must be between 1 and 2000")

        return normalized_query

    def build(
        self,
        query: str,
        context: ContextResult,
    ) -> PromptResult:
        normalized_query = self._normalize_query(query)

        if not isinstance(context, ContextResult):
            raise TypeError("Context must be a ContextResult")

        allowed_sources = [
            f"Source {number}" for number in range(1, len(context.selected_hits) + 1)
        ]

        payload = {
            "question": normalized_query,
            "context": context.text,
            "allowed_sources": allowed_sources,
        }

        user_message = json.dumps(
            payload,
            ensure_ascii=False,
        )

        return PromptResult(
            developer_message=SUPPORT_ASSISTANT_INSTRUCTIONS,
            user_message=user_message,
        )

    def build_agent(
        self,
        query: str,
    ) -> PromptResult:
        normalized_query = self._normalize_query(query)
        payload = {
            "question": normalized_query,
        }
        user_message = json.dumps(
            payload,
            ensure_ascii=False,
        )

        return PromptResult(
            developer_message=SUPPORT_AGENT_INSTRUCTIONS,
            user_message=user_message,
        )
