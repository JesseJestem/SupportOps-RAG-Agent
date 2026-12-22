from openai import OpenAI

from supportops.config import AppConfig
from supportops.context.builder import ContextBuilder
from supportops.ingestion.models import Chunk
from supportops.llm.openai_provider import OpenAILLMProvider
from supportops.prompts.builder import PromptBuilder
from supportops.storage.models import SearchHit


def main() -> None:
    config = AppConfig()

    query = "How can I reset my password?"

    content = (
        "To reset your password, open account settings, "
        "navigate to the Security section, select Reset Password, "
        "and follow the verification instructions."
    )

    chunk = Chunk(
        chunk_id="account/password_reset.md::0",
        document_id="account/password_reset.md",
        title="Password Reset",
        category="account",
        file_type="md",
        source="account/password_reset.md",
        content=content,
        chunk_index=0,
        start_char=0,
        end_char=len(content),
    )

    hit = SearchHit(
        chunk=chunk,
        distance=0.1,
    )

    context_builder = ContextBuilder(
        encoding_name=config.context_encoding,
        max_tokens=config.max_context_tokens,
    )

    context = context_builder.build([hit])

    prompt_builder = PromptBuilder()

    prompt = prompt_builder.build(
        query=query,
        context=context,
    )

    with OpenAI(
        timeout=30.0,
        max_retries=0,
    ) as client:
        provider = OpenAILLMProvider(
            client=client,
            model=config.llm_model,
            reasoning_effort=config.reasoning_effort,
            max_output_tokens=config.max_output_tokens,
        )

        result = provider.generate(prompt)

    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
