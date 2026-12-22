from collections.abc import Iterator
from contextlib import ExitStack, contextmanager

import chromadb
from openai import OpenAI

from supportops.answers.validator import AnswerValidator
from supportops.config import AppConfig
from supportops.context.builder import ContextBuilder
from supportops.embeddings.openai_provider import OpenAIEmbeddingProvider
from supportops.llm.openai_provider import OpenAILLMProvider
from supportops.prompts.builder import PromptBuilder
from supportops.services.chat import ChatService
from supportops.services.retrieval import RetrievalService
from supportops.storage.chroma_store import ChromaVectorStore


@contextmanager
def build_chat_service(
    config: AppConfig,
) -> Iterator[ChatService]:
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

        yield service
