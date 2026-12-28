from supportops.actions.models import ActionUser, PendingAction, StoredAction
from supportops.actions.service import ActionService
from supportops.agents.loop import AgentLoop
from supportops.answers.models import AnswerDecision


class AgentChatService:
    def __init__(
        self,
        agent_loop: AgentLoop,
        action_service: ActionService,
    ) -> None:
        self._agent_loop = agent_loop
        self._action_service = action_service

    def run(
        self,
        query: str,
        user: ActionUser,
    ) -> AnswerDecision | StoredAction:
        result = self._agent_loop.run(query=query)

        if isinstance(result, PendingAction):
            return self._action_service.register(
                pending=result,
                user=user,
            )

        return result
