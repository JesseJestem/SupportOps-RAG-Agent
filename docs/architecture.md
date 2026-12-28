# SupportOps architecture

The [application factory](../src/supportops/main.py) shares chat services across requests. With a configured demo token it also builds the agent and initializes SQLite. [Bootstrap](../src/supportops/bootstrap.py) builds the clients and injects the providers. Each call keeps its own hits, prompt and answer. Indexing runs separately from server startup.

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

### Basic chat

1. [Retrieval](../src/supportops/services/retrieval.py) embeds the trimmed question and returns ranked hits with chunks and distances. The service accepts an optional category filter internally.
2. [Filtering](../src/supportops/retrieval/relevance.py) keeps distances at or below the cutoff in the original order.
3. [Context construction](../src/supportops/context/builder.py) deduplicates chunk IDs. It counts tokens for the full candidate text, including labels and separators, because token counts can change at text boundaries. It skips oversized chunks and continues. Empty selection ends generation before the model call.
4. [Prompt construction](../src/supportops/prompts/builder.py) keeps static instructions in the developer message and serializes the question, context and allowed labels as JSON in the user message.
5. The [Responses API adapter](../src/supportops/llm/openai_provider.py) sends the configured model, reasoning effort and output token limit with a strict JSON schema. It expects one completed assistant message with one text item. It validates the answer and a status of `answered` or `abstained`. It records the response ID, returned model and optional token usage.
6. [Citation validation](../src/supportops/citations/validator.py) maps one-based markers such as `[Source 1]` to selected chunks. Repeated labels appear once. Different labels can resolve to the same document. The scanner can miss unconventional references.

### Model configuration and tokenization

[AppConfig](../src/supportops/config.py) defines the default generation model and reasoning effort. Bootstrap passes both settings explicitly to the LLM provider.

The application supports three reasoning levels, `none`, `low` and `medium`. The [shared type](../src/supportops/llm/models.py) defines the accepted values. The provider validates the selected level before sending it through `reasoning.effort`.

The generation model and context encoding are configured independently. The context builder loads its encoding once during initialization and uses `encode_ordinary()` to count tokens in formatted evidence.

The default context encoding is `o200k_base`. It provides a local estimate for context selection. Actual API token usage may differ. The context budget excludes developer instructions, request framing and generated output.

The [ingestion tokenizer](../src/supportops/ingestion/tokenizer.py) continues to use the embedding model for tokenization. Changing the generation model alone does not require reindexing. Switching to an incompatible embedding model requires rebuilding the document vectors.

### Agent chat and actions

[Authentication](../src/supportops/api/auth.py) maps the bearer token to a fixed demo identity. The server reads `SUPPORTOPS_DEMO_TOKEN` and `SUPPORTOPS_READONLY_TOKEN` from the environment. The second identity can ask questions but cannot register or confirm tickets.

[Agent chat](../src/supportops/api/agent_chat.py) accepts only `message`. The [loop](../src/supportops/agents/loop.py) keeps context, counters and search history local to each run. It allows up to four model steps and three tool calls. The application carries conversation history between steps and pairs each search output with its call ID. Repeated searches or exhausted limits lead to abstention.

[Tool validation](../src/supportops/tools/calls.py) rejects duplicate JSON keys and unexpected fields. Search accepts only a query. The application filters results, preserves existing citations and sends newly added evidence to the model. A ticket proposal contains only a title and description. The loop stops and the [chat service](../src/supportops/services/agent_chat.py) registers the proposal before returning a preview.

The response discriminator `kind` selects `answer`, `abstention` or `pending_action`. The [action routes](../src/supportops/api/actions.py) take a UUID in the path and reject nonempty bodies. Confirm returns `ticket_created`. Cancel returns `action_cancelled`.

The [store](../src/supportops/actions/store.py) opens a connection per transaction. It uses `BEGIN IMMEDIATE` before reading the action. Confirmation checks ownership and state, then inserts the ticket and marks the action executed atomically. A unique action ID in the ticket table prevents duplicate writes. Retrying a completed operation returns the existing result. Pending actions expire after 15 minutes by default.

## Errors and abstention

The [chat route](../src/supportops/api/chat.py) maps application exceptions to HTTP responses. The [answer validator](../src/supportops/answers/validator.py) keeps abstention reasons internal.

| Condition | HTTP | Client result |
|---|---:|---|
| Empty context, model abstention, missing citation or rejected marker | 200 | Fixed fallback and empty sources |
| Provider refusal (`LLMRefusalError`) | 200 | “I cannot assist with this request.” and empty sources |
| Missing or invalid bearer token on protected routes | 401 | Authentication required |
| Ticket permission denied | 403 | Permission denied |
| Unknown action or ownership mismatch | 404 | Action not found |
| Incompatible action state | 409 | Conflict |
| Expired action | 410 | Action has expired |
| Invalid chat request | 422 | Validation details |
| Incomplete or invalid model output | 502 | Invalid response from upstream service |
| Retrieval or model request failure | 503 | Service temporarily unavailable |

| Internal failure | Exception |
|---|---|
| Document processing fails during ingestion | `IngestionError` with the failed step and document ID |
| Query embedding or vector lookup fails | `RetrievalError` |
| Unknown tool or invalid search arguments | `UnknownToolError` or `ToolValidationError` |
| Tool retrieval fails | `ToolExecutionError` with the original cause |
| Unknown context encoding | `ValueError` during context builder initialization |

## Runtime configuration

Pass a frozen [AppConfig](../src/supportops/config.py) to `create_app` to override server defaults. The OpenAI client reads `OPENAI_API_KEY` from the environment. Keep credentials outside the repository.

| Field | Default | Meaning |
|---|---|---|
| `actions_db_path` | `.supportops/actions.db` | SQLite file for actions and mock tickets |
| `chroma_path` | `.chroma` | Local database directory |
| `collection_name` | `supportops_knowledge_base` | Indexed collection |
| `embedding_model` | `text-embedding-3-small` | Must match the embedding provider |
| `llm_model` | `gpt-6-luna` | Generation model for the Responses API |
| `reasoning_effort` | `none` | Supported values are `none`, `low` and `medium` |
| `context_encoding` | `o200k_base` | Local encoding for context token estimation |
| `max_context_tokens` | 2000 | Positive limit for formatted evidence only |
| `max_output_tokens` | 512 | Generation limit including reasoning tokens |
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

## Testing and continuous integration

The [CI workflow](../.github/workflows/ci.yml) runs on pushes and pull requests targeting `dev` and `main`. It uses Python 3.13 on Ubuntu with pip caching and read-only repository permissions.

The workflow runs dependency checks, Ruff, mypy and pytest without OpenAI credentials. Integration tests use local Chroma and substitute providers.

The [LLM smoke test](../experiments/llm_smoke.py) sends a live request using fictional evidence and the configured generation settings. It runs separately from CI and requires an API key.

The [concurrency experiment](../experiments/README.md) runs in a separate application.
