from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from supportops.actions.exceptions import (
    ActionPermissionError,
    ActionStorageError,
)
from supportops.actions.models import ActionUser
from supportops.api.agent_schemas import (
    AgentAbstentionResponse,
    AgentChatRequest,
    AgentChatResponse,
    to_agent_chat_response,
)
from supportops.api.auth import get_current_user
from supportops.api.dependencies import get_agent_chat_service
from supportops.llm.exceptions import (
    LLMRefusalError,
    LLMRequestError,
    LLMResponseError,
)
from supportops.services.agent_chat import AgentChatService
from supportops.tools.exceptions import (
    ToolExecutionError,
    ToolValidationError,
    UnknownToolError,
)

router = APIRouter(tags=["Agent"])


@router.post("/agent/chat", response_model=AgentChatResponse)
def agent_chat(
    request: AgentChatRequest,
    user: Annotated[ActionUser, Depends(get_current_user)],
    service: Annotated[AgentChatService, Depends(get_agent_chat_service)],
) -> AgentChatResponse:
    try:
        result = service.run(
            query=request.message,
            user=user,
        )

        return to_agent_chat_response(result)

    except ActionPermissionError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Permission denied",
        ) from exc

    except (LLMRequestError, ToolExecutionError, ActionStorageError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Service temporarily unavailable",
        ) from exc

    except LLMRefusalError:
        return AgentAbstentionResponse(
            kind="abstention",
            answer="I cannot assist with this request.",
            sources=[],
        )

    except (LLMResponseError, ToolValidationError, UnknownToolError) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Invalid response from upstream service",
        ) from exc
