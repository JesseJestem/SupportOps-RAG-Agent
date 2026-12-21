import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from supportops.llm.exceptions import LLMRequestError
from supportops.llm.models import LLMResult
from supportops.prompts.models import PromptResult
from supportops.services.chat import ChatService

from .fakes import ACCOUNT, BILLING, PASSWORD, REFUND, SECURITY, TWO_FA, FakeLLMProvider, respond


@pytest.mark.parametrize("fail_password", [False, True], ids=["both-ok", "one-failure"])
def test_concurrent_requests(
    rag_app: FastAPI,
    rag_service: ChatService,
    rag_client: TestClient,
    llm_provider: FakeLLMProvider,
    fail_password: bool,
) -> None:
    barrier = Barrier(2, timeout=10)

    def overlap(prompt: PromptResult) -> LLMResult:
        payload = json.loads(prompt.user_message)
        question = payload["question"]
        assert rag_app.state.chat_service is rag_service
        barrier.wait()
        if question == PASSWORD and fail_password:
            raise LLMRequestError("private failure")
        return respond(prompt)

    llm_provider.behavior = overlap
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(rag_client.post, "/chat", json={"message": PASSWORD})
        second = pool.submit(rag_client.post, "/chat", json={"message": REFUND})
        password = first.result(timeout=20)
        refund = second.result(timeout=20)

    assert len(llm_provider.prompts) == 2
    payloads = [json.loads(prompt.user_message) for prompt in llm_provider.prompts]
    contexts = {p["question"]: p["context"] for p in payloads}
    assert ACCOUNT in contexts[PASSWORD] and BILLING not in contexts[PASSWORD]
    assert BILLING in contexts[REFUND] and ACCOUNT not in contexts[REFUND]
    if fail_password:
        assert password.status_code == 503
        assert password.json() == {"detail": "Service temporarily unavailable"}
    else:
        assert password.status_code == 200
        assert password.json() == {
            "answer": "Reset instructions. [Source 1]",
            "sources": [f"Source 1: {ACCOUNT}"],
        }
    assert refund.status_code == 200
    assert refund.json() == {
        "answer": "Refund instructions. [Source 1]",
        "sources": [f"Source 1: {BILLING}"],
    }

    llm_provider.behavior = respond
    followup = rag_client.post("/chat", json={"message": TWO_FA})
    assert followup.status_code == 200
    assert followup.json() == {
        "answer": "2FA instructions. [Source 1]",
        "sources": [f"Source 1: {SECURITY}"],
    }
    assert len(llm_provider.prompts) == 3
