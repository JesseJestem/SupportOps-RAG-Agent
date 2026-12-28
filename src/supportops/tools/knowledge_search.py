from supportops.retrieval.relevance import (
    filter_relevant_hits,
    validate_max_distance,
)
from supportops.services.exceptions import RetrievalError
from supportops.services.retrieval import RetrievalService
from supportops.tools.exceptions import ToolExecutionError
from supportops.tools.models import (
    KnowledgeSearchArgs,
    KnowledgeSearchResult,
)


class KnowledgeSearchTool:
    _NAME = "search_knowledge_base"

    def __init__(
        self,
        retrieval_service: RetrievalService,
        top_k: int = 5,
        max_distance: float = 0.6,
    ) -> None:
        if not isinstance(top_k, int) or isinstance(top_k, bool):
            raise TypeError("top_k must be an integer")
        if not 1 <= top_k <= 20:
            raise ValueError("top_k must be between 1 and 20")

        validate_max_distance(max_distance)

        self._retrieval_service = retrieval_service
        self._top_k = top_k
        self._max_distance = max_distance

    @property
    def name(self) -> str:
        return self._NAME

    def execute(
        self,
        args: KnowledgeSearchArgs,
    ) -> KnowledgeSearchResult:
        if not isinstance(args, KnowledgeSearchArgs):
            raise TypeError("args must be KnowledgeSearchArgs")

        try:
            hits = self._retrieval_service.retrieve(
                query=args.query,
                top_k=self._top_k,
            )
        except RetrievalError as exc:
            raise ToolExecutionError("Knowledge search failed") from exc

        relevant_hits = filter_relevant_hits(
            hits=hits,
            max_distance=self._max_distance,
        )

        return KnowledgeSearchResult(
            query=args.query,
            hits=relevant_hits,
        )
