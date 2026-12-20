from supportops.answers.validator import AnswerValidator
from supportops.context.builder import ContextBuilder
from supportops.llm.provider import LLMProvider
from supportops.prompts.builder import PromptBuilder
from supportops.retrieval.relevance import (
    filter_relevant_hits,
    validate_max_distance,
)
from supportops.schemas import ChatRequest, ChatResponse
from supportops.services.retrieval import RetrievalService


class ChatService:
    def __init__(
        self,
        retrieval_service: RetrievalService,
        context_builder: ContextBuilder,
        prompt_builder: PromptBuilder,
        llm_provider: LLMProvider,
        answer_validator: AnswerValidator,
        max_distance: float,
    ) -> None:
        validate_max_distance(max_distance)

        self._retrieval_service = retrieval_service
        self._context_builder = context_builder
        self._prompt_builder = prompt_builder
        self._llm_provider = llm_provider
        self._answer_validator = answer_validator
        self._max_distance = max_distance

    def generate_answer(self, request: ChatRequest) -> ChatResponse:
        hits = self._retrieval_service.retrieve(
            query=request.message,
            top_k=request.top_k,
        )

        relevant_hits = filter_relevant_hits(
            hits=hits,
            max_distance=self._max_distance,
        )

        context = self._context_builder.build(hits=relevant_hits)

        if not context.selected_hits:
            decision = self._answer_validator.abstain(reason="no_context")

            return ChatResponse(
                answer=decision.answer,
                sources=decision.sources,
            )

        prompt = self._prompt_builder.build(
            query=request.message,
            context=context,
        )

        result = self._llm_provider.generate(
            prompt=prompt,
        )

        decision = self._answer_validator.validate(
            result=result,
            context=context,
        )

        return ChatResponse(
            answer=decision.answer,
            sources=decision.sources,
        )
