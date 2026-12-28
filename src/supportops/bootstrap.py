from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import chromadb
from openai import OpenAI

from supportops.actions.service import ActionService
from supportops.actions.store import SQLiteActionStore
from supportops.agents.loop import AgentLoop
from supportops.agents.openai_provider import OpenAIAgentProvider
from supportops.answers.validator import AnswerValidator
from supportops.config import AppConfig
from supportops.context.builder import ContextBuilder
from supportops.embeddings.openai_provider import OpenAIEmbeddingProvider
from supportops.llm.openai_provider import OpenAILLMProvider
from supportops.prompts.builder import PromptBuilder
from supportops.services.agent_chat import AgentChatService
from supportops.services.chat import ChatService
from supportops.services.retrieval import RetrievalService
from supportops.storage.chroma_store import ChromaVectorStore
from supportops.tools.calls import search_definition, ticket_definition
from supportops.tools.knowledge_search import KnowledgeSearchTool


@dataclass(frozen=True)
class AppServices:
    chat: ChatService
    agent_chat: AgentChatService | None
    actions: ActionService | None


@contextmanager
def build_services(
    config: AppConfig,
) -> Iterator[AppServices]:
    with ExitStack() as stack:
        client = stack.enter_context(
            OpenAI(
                timeout=config.timeout,
                max_retries=config.max_retries,
            )
        )

        embedding_provider = OpenAIEmbeddingProvider(client=client)
        if embedding_provider.model != config.embedding_model:
            raise ValueError(
                "Configured embedding model is not supported by the embedding provider"
            )

        chroma_client = chromadb.PersistentClient(
            path=str(config.chroma_path),
        )
        close_chroma = getattr(chroma_client, "close", None)
        if callable(close_chroma):
            stack.callback(close_chroma)

        store = ChromaVectorStore(
            client=chroma_client,
            embedding_model=embedding_provider.model,
            dimensions=embedding_provider.dimensions,
            collection_name=config.collection_name,
        )

        retrieval_service = RetrievalService(
            provider=embedding_provider,
            store=store,
        )

        llm_provider = OpenAILLMProvider(
            client=client,
            model=config.llm_model,
            reasoning_effort=config.reasoning_effort,
            max_output_tokens=config.max_output_tokens,
        )

        context_builder = ContextBuilder(
            encoding_name=config.context_encoding,
            max_tokens=config.max_context_tokens,
        )

        prompt_builder = PromptBuilder()

        answer_validator = AnswerValidator()

        service = ChatService(
            retrieval_service=retrieval_service,
            context_builder=context_builder,
            prompt_builder=prompt_builder,
            llm_provider=llm_provider,
            answer_validator=answer_validator,
            max_distance=config.max_distance,
        )

        if config.demo_token is None and config.readonly_token is None:
            yield AppServices(
                chat=service,
                agent_chat=None,
                actions=None,
            )
            return

        search_tool = KnowledgeSearchTool(
            retrieval_service=retrieval_service,
            max_distance=config.max_distance,
        )

        agent_provider = OpenAIAgentProvider(
            client=client,
            model=config.llm_model,
            reasoning_effort=config.reasoning_effort,
            tool_definitions=[
                search_definition(search_tool),
                ticket_definition(),
            ],
            max_output_tokens=config.max_output_tokens,
        )

        agent_loop = AgentLoop(
            agent_provider=agent_provider,
            search_tool=search_tool,
            context_builder=context_builder,
            prompt_builder=prompt_builder,
            answer_validator=answer_validator,
        )

        config.actions_db_path.parent.mkdir(parents=True, exist_ok=True)
        action_store = SQLiteActionStore(
            db_path=config.actions_db_path,
        )
        action_store.initialize()

        action_service = ActionService(
            store=action_store,
        )

        agent_chat_service = AgentChatService(
            agent_loop=agent_loop,
            action_service=action_service,
        )

        yield AppServices(
            chat=service,
            agent_chat=agent_chat_service,
            actions=action_service,
        )


@contextmanager
def build_chat_service(
    config: AppConfig,
) -> Iterator[ChatService]:
    with build_services(config) as service:
        yield service.chat
