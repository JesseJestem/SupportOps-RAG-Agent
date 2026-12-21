from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from supportops.api.dependencies import get_chat_service
from supportops.llm.exceptions import (
    LLMRefusalError,
    LLMRequestError,
    LLMResponseError,
)
from supportops.schemas import ChatRequest, ChatResponse
from supportops.services.chat import ChatService
from supportops.services.exceptions import RetrievalError

router = APIRouter(
    tags=["Chat"],
)


@router.post("/chat", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    chat_service: Annotated[
        ChatService,
        Depends(get_chat_service),
    ],
) -> ChatResponse:
    try:
        return chat_service.generate_answer(request)

    except (RetrievalError, LLMRequestError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Service temporarily unavailable",
        ) from exc

    except LLMRefusalError:
        return ChatResponse(
            answer="I cannot assist with this request.",
            sources=[],
        )

    except LLMResponseError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Invalid response from upstream service",
        ) from exc
