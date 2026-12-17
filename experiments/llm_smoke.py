from openai import OpenAI

from supportops.context.builder import ContextBuilder
from supportops.ingestion.models import Chunk
from supportops.llm.openai_provider import OpenAILLMProvider
from supportops.prompts.builder import PromptBuilder
from supportops.storage.models import SearchHit


def main() -> None:
    model = "gpt-4o-mini"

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
        model=model,
        max_tokens=2000,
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
            model=model,
            max_output_tokens=512,
        )

        result = provider.generate(prompt)

    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
