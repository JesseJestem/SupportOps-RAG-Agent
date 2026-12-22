# SupportOps architecture

The [application factory](../src/supportops/main.py) creates one chat service per application lifespan. [Bootstrap](../src/supportops/bootstrap.py) builds the clients and injects the providers. Each call keeps its own hits, prompt and answer. Indexing runs separately from server startup.

## HTTP contracts

[Request and response models](../src/supportops/schemas.py) define the chat payloads. [GET /health](../src/supportops/api/health.py) returns `{"status":"ok"}` without probing external services.

| POST /chat field | Contract |
|---|---|
| Request `message` | String of 1–2,000 characters after trimming |
| Request `top_k` | Optional strict integer from 1 to 20, default 5 |
| Response `answer` | Generated text, abstention message or provider refusal |
| Response `sources` | List of labels and document paths in first-citation order |

## Component contracts

### Offline indexing

| Component | Input and output |
|---|---|
| [Loader](../src/supportops/ingestion/loader.py) | Reads local UTF-8 Markdown and TXT files in sorted path order. Relative paths identify documents. |
| [Normalizer](../src/supportops/ingestion/normalizer.py) | Converts line endings to LF, applies Unicode NFC and trims outer blank lines. |
| [Chunker](../src/supportops/ingestion/chunker.py) | Slices normalized text into overlapping windows and shrinks oversized windows. Each chunk keeps its source, index and character offsets. |
| [Embedding provider](../src/supportops/embeddings/openai_provider.py) | Converts individual texts or batches into ordered vectors of 1,536 dimensions. |
| [Chroma store](../src/supportops/storage/chroma_store.py) | Stores explicit vectors and metadata. Checks model, dimensions and cosine distance settings. Splits writes and deletes at the client batch limit. |
| [Pipeline](../src/supportops/ingestion/pipeline.py) | Rejects duplicate document IDs. Processes one document at a time and reports document, upsert, deletion and collection counts. |

The pipeline looks up previous chunk IDs and removes obsolete ones only after upsert succeeds. A failed batch can leave partial updates. Rerun indexing with the same root and collection to reconcile documents still on disk. Repeated runs regenerate embeddings. Use a separate collection for a different root to avoid relative path collisions.

### Online chat

1. [Retrieval](../src/supportops/services/retrieval.py) embeds the trimmed question and returns ranked hits with chunks and distances. The service accepts an optional category filter internally.
2. [Filtering](../src/supportops/retrieval/relevance.py) keeps distances at or below the cutoff in the original order.
3. [Context construction](../src/supportops/context/builder.py) deduplicates chunk IDs. It counts tokens for the full candidate text, including labels and separators, because token counts can change at text boundaries. It skips oversized chunks and continues. Empty selection ends generation before the model call.
4. [Prompt construction](../src/supportops/prompts/builder.py) keeps static instructions in the developer message and serializes the question, context and allowed labels as JSON in the user message.
5. The [Responses API adapter](../src/supportops/llm/openai_provider.py) expects one completed assistant message with one text item. It validates structured JSON containing an answer and a status of `answered` or `abstained`. It records the response ID, returned model and optional token usage.
6. [Citation validation](../src/supportops/citations/validator.py) maps one-based markers such as `[Source 1]` to selected chunks. Repeated labels appear once. Different labels can resolve to the same document. The scanner can miss unconventional references.

### Standalone search tool on dev

[Dispatch](../src/supportops/tools/calls.py) accepts a call ID, tool name and raw JSON arguments. It checks the name before parsing and rejects duplicate keys. The [argument contract](../src/supportops/tools/models.py) permits only a trimmed `query` of 1–2,000 characters.

[Knowledge search](../src/supportops/tools/knowledge_search.py) uses retrieval and filtering with constructor settings. It returns the query and filtered hits, possibly empty. Dispatch pairs this result with the original call ID. This path performs no answer generation and has no connection to the chat route.

## Errors and abstention

The [chat route](../src/supportops/api/chat.py) maps application exceptions to HTTP responses. The [answer validator](../src/supportops/answers/validator.py) keeps abstention reasons internal.

| Condition | HTTP | Client result |
|---|---:|---|
| Empty context, model abstention, missing citation or rejected marker | 200 | Fixed fallback and empty sources |
| Provider refusal (`LLMRefusalError`) | 200 | “I cannot assist with this request.” and empty sources |
| Invalid chat request | 422 | Validation details |
| Incomplete or invalid model output | 502 | Invalid response from upstream service |
| Retrieval or model request failure | 503 | Service temporarily unavailable |

| Internal failure | Exception |
|---|---|
| Document processing fails during ingestion | `IngestionError` with the failed step and document ID |
| Query embedding or vector lookup fails | `RetrievalError` |
| Unknown tool or invalid search arguments | `UnknownToolError` or `ToolValidationError` |
| Tool retrieval fails | `ToolExecutionError` with the original cause |

## Runtime configuration

Pass a frozen [AppConfig](../src/supportops/config.py) to `create_app` to override server defaults. The OpenAI client reads `OPENAI_API_KEY` from the environment. Keep credentials outside the repository.

| Field | Default | Meaning |
|---|---|---|
| `chroma_path` | `.chroma` | Local database directory |
| `collection_name` | `supportops_knowledge_base` | Indexed collection |
| `embedding_model` | `text-embedding-3-small` | Must match the embedding provider |
| `llm_model` | [Tech stack](../README.md#tech-stack) | Selects generation model and context tokenizer |
| `max_context_tokens` | 2000 | Positive limit for formatted evidence only |
| `max_output_tokens` | 512 | Positive generation limit |
| `max_distance` | 0.6 | Finite cosine distance from 0 to 2 |
| `timeout` | 30 seconds | Positive SDK timeout |
| `max_retries` | 2 | Nonnegative SDK retry limit |

## Indexing CLI

Run `python -m supportops.cli --help` from the repository root. The [CLI](../src/supportops/cli.py) has separate settings. Match the server directory and collection when overriding them.

| Option | Default | Purpose |
|---|---|---|
| `--root` | [data/knowledge_base](../data/knowledge_base/) | Input directory |
| `--db-path` | `.chroma` | Persistent database directory |
| `--collection` | `supportops_knowledge_base` | Destination collection |
| `--max-tokens` | 256 | 1–8,191 tokens per chunk |
| `--chunk-size` | 1000 | Positive character window |
| `--chunk-overlap` | 100 | Nonnegative overlap below window size |
| `--batch-size` | 32 | 1–32 texts per embedding request |

Exit code 0 means success or help, 1 means execution failed, and 2 means argument parsing or ingestion configuration failed.

The [concurrency experiment](../experiments/README.md) runs in a separate application.
