# SupportOps RAG Agent

**FastAPI support assistant with retrieval-augmented generation and source citations**

SupportOps RAG Agent is a Python portfolio project exploring how retrieval-augmented generation (RAG) and LLM tool calling can support SaaS customer service workflows. The goal is a reliable, testable assistant that answers questions using a knowledge base, cites its sources, and creates mock support tickets only after explicit user confirmation.

> **Stable release:** [v0.3.0](https://github.com/JesseJestem/SupportOps-RAG-Agent/releases/tag/v0.3.0) — Basic RAG Pipeline & Chat API, published December 21, 2026.
> **Stage 2 complete.** The chat endpoint retrieves evidence, generates answers and checks source references. See [PROGRESS.md](PROGRESS.md) for verification details.
> **Next milestone:** Stage 3 — Agent & Tool Calling.

## Overview

The assistant retrieves fictional SupportOps documentation, generates an answer and checks its inline source references. It abstains when the selected context is empty or citations fail validation. Tool calling, confirmed mock tickets and reproducible quality evaluation are planned. The project uses plain Python components to keep each step visible and testable.

## Current Features

- Installable Python package using a `src` layout and `pyproject.toml`.
- FastAPI application with `GET /health` and an integrated synchronous `POST /chat` endpoint.
- Pydantic v2 request/response validation, whitespace normalization, and strict retrieval parameter constraints.
- Application factory, lifespan-managed clients, an injectable service factory and request-local RAG data.
- Swagger UI, ReDoc, and generated OpenAPI specification.
- Six fictional Markdown and TXT support documents across account, billing, and troubleshooting categories.
- Typed internal `Document` model with content validation and source metadata.
- Recursive UTF-8 document loading, case-insensitive format filtering, deterministic ordering, and stable relative-path identifiers.
- Fail-fast behavior for invalid supported documents; unsupported files are skipped during directory traversal.
- Conservative text normalization: LF line endings, Unicode NFC, and removal of leading and trailing blank lines while preserving internal whitespace and Markdown structure.
- Non-mutating document normalization with metadata preservation and Pydantic revalidation.
- Character-based sliding-window chunking with configurable size and overlap, deterministic identifiers, and source metadata propagation.
- Typed `Chunk` model with strict nonnegative indices and cross-field character-offset validation.
- Linear-time boundary trimming in the normalizer using indices and slicing.
- Model-specific token counting with `tiktoken`, including literal treatment of special-token-like text.
- Token-aware character slicing with dynamic window reduction, bounded overlap, exact character offsets, and configurable token limits.
- Provider-independent `EmbeddingProvider` protocol and an injected OpenAI SDK adapter.
- Synchronous single-text and batched embeddings using `text-embedding-3-small` (1536 dimensions).
- Input validation before any API request, response index validation, order restoration, dimension and finite-value checks, and application-level error translation.
- Deterministic fake provider and mocked SDK calls for embedding tests without API credentials.
- Local Chroma 1.x vector store with explicit embeddings, cosine distance, persistent or ephemeral client injection, and collection-level model/dimension compatibility checks.
- Validated upsert, vector queries with optional category filtering, record counts, document-scoped ID lookup, and deletion by chunk ID.
- Typed `SearchHit` results with finite distances and reconstructed, validated `Chunk` objects.
- Shared `EmbeddingError` base class for request and response failures.
- Chroma write and delete batching based on the client-reported maximum batch size.
- Typed ingestion configuration and result models; document-by-document ingestion with provider/store compatibility checks, duplicate-document detection, stable-ID upsert, and stale-chunk deletion.
- Fail-fast document processing with stage-specific exceptions and preserved causes; no automatic removal of documents missing from the input directory.
- CLI composition root with configurable paths, chunking settings, SDK batch size, timeout, retries, and process exit codes.
- Failure-injection integration tests verify partial upsert and delete failures, intermediate database state, exception chaining, and reconciliation after a successful rerun.
- Cross-process persistence test verifies that an independently reopened database retains records, complete chunk metadata, cosine distances, and category filtering.
- Read-only `VectorSearchStore` protocol and independently callable `RetrievalService`, with constructor-injected provider and store, embedding model/dimension compatibility checks, strict query/top-k/category validation, and typed ranked results.
- Stage-specific `RetrievalError` with preserved exception causes; successful empty results are distinct from operational failures.
- Retrieval unit tests with spec-constrained mocks and real local Chroma integration tests using a deterministic fake embedding provider.
- Typed `ContextResult` and independently callable `ContextBuilder` with configurable model-specific token counting and a default retrieved-context budget of 2000 tokens.
- Ordered greedy context selection, first-occurrence chunk-ID deduplication, whole-candidate token counting including source headers and separators, and oversized-chunk skipping without text truncation.
- Sequential source labels, original chunk content and metadata preservation, and cross-field context result validation.
- Deterministic context construction tested with real tiktoken encodings, synthetic SearchHit objects, Unicode content and exact token-budget boundaries.
- Provider-independent `PromptResult` and stateless `PromptBuilder` with separate static developer instructions and JSON-serialized dynamic user data.
- Grounding, citation, insufficient-evidence, conflicting-evidence, scope, and instruction-boundary policies defined in a dedicated application-owned constant.
- Allowed source identifiers derived from selected hits rather than document text; deterministic JSON construction preserves Unicode, source data, and input structure.
- Provider-independent `LLMProvider` protocol and synchronous `OpenAILLMProvider` adapter using OpenAI Responses API with constructor-injected client, configurable model, and output-token limit.
- Structured Outputs with strict JSON Schema, explicit developer/user message roles, and separate Pydantic validation of generated answers, token usage, and response metadata.
- Explicit handling of incomplete responses, refusal content, unexpected output types, malformed JSON, and API errors with typed application exceptions and preserved causes.
- Actual response model, response ID, and optional token usage retained in `LLMResult`; no adapter-level retry loop or fabricated usage values.
- Standalone live generation smoke-test script using synthetic support evidence, ContextBuilder, PromptBuilder, and the OpenAI adapter.
- Standalone cosine-distance relevance filtering with a caller-supplied finite threshold in [0, 2], inclusive boundary handling, order preservation, and no mutation or provider calls.
- Programmatic citation extraction and validation using strict `[Source N]` markers, selected-hit source mapping, duplicate-label removal, and rejection of malformed recognized or unknown references.
- Explicit generated-answer status (`answered` or `abstained`) propagated through Structured Outputs, application models, and developer policy.
- Typed `AnswerDecision` and deterministic fail-closed answer validation, preserving accepted answers and returning a fixed safe response, empty sources, and an internal reason when evidence is missing or citations are invalid.
- 873 defined test cases across 27 modules, including 29 HTTP integration cases with isolated Chroma storage and deterministic providers.
- Standalone FastAPI concurrency experiment and HTTP benchmark.
- Ruff and mypy development tooling.

The ingestion CLI builds a persistent Chroma index. The chat API uses that index at request time. Starting the server does not index documents.

## Tech Stack

| Category | Technologies | Status |
|---|---|---|
| Language | Python 3.12+ | Implemented |
| Backend | FastAPI, Uvicorn | Implemented |
| Validation | Pydantic v2 | Implemented |
| Document loading | pathlib, UTF-8 Markdown/TXT | Implemented |
| Text normalization | unicodedata, Unicode NFC | Implemented |
| Text chunking | Character-based and token-aware sliding windows | Implemented |
| Tokenization | tiktoken, model-specific BPE encodings | Implemented |
| Testing | pytest, httpx2 | In use |
| Code quality | Ruff, mypy | In use |
| Embeddings | OpenAI Python SDK, Embeddings API, typing.Protocol | Adapter implemented |
| Vector database | Chroma (`chromadb>=1.0,<2`), HNSW configuration, cosine distance | Storage adapter implemented |
| Ingestion orchestration | Python, Pydantic, argparse | Pipeline and CLI implemented |
| Retrieval | Python, typing.Protocol, Chroma vector search | Standalone service implemented |
| Context construction | Python, Pydantic, tiktoken | Standalone builder implemented |
| Prompt construction | Python, Pydantic, standard-library json | Standalone builder implemented |
| LLM | OpenAI Python SDK, Responses API, JSON Schema, typing.Protocol | Standalone adapter implemented |
| Answer validation | Python, standard-library re, Pydantic | Standalone relevance, citations and abstention implemented |
| Containerization | Docker | Planned |
| CI/CD | GitHub Actions | Planned |

## Getting Started

### Prerequisites

- Python 3.12 or higher; development uses Python 3.13 on Windows.
- Git and pip.

The default application requires `OPENAI_API_KEY` in the process environment at startup. Live embedding and answer generation use network access and may incur charges. Keep credentials out of source control. Automated tests use controlled providers and temporary local storage. An uncached tokenizer vocabulary may require an initial download.

### Installation

```bash
git clone https://github.com/JesseJestem/SupportOps-RAG-Agent.git
cd SupportOps-RAG-Agent
git switch main
python -m venv .venv
```

Use `main` for the stable application and `dev` for ongoing development. To reproduce the published release exactly, run `git switch --detach v0.3.0` after cloning.

Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux / macOS:

```bash
source .venv/bin/activate
```

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pip check
```

Editable installation makes source changes available without reinstalling. Dependency versions are not fully locked.

### Running the Application

From the repository root, activate the environment and configure `OPENAI_API_KEY` locally. For a new index, run the ingestion CLI once before launching the server. Repeat ingestion after changing the knowledge base.

```bash
python -m supportops.cli
```

Start the server from the same working directory so both processes resolve `.chroma` to the same location.

```bash
python -m uvicorn supportops.main:app --reload
```

`--reload` is intended for local development only.

| Resource | URL |
|---|---|
| Health check | http://127.0.0.1:8000/health |
| Swagger UI | http://127.0.0.1:8000/docs |
| ReDoc | http://127.0.0.1:8000/redoc |
| OpenAPI schema | http://127.0.0.1:8000/openapi.json |

Open Swagger UI and send `{"message":"How can I reset my password?","top_k":5}` to `POST /chat`. Inspect both the answer and the returned source labels. If every question produces an abstention, check that the CLI populated the same collection, then inspect the distance threshold and token budget.

To exercise the service directly with three support questions and one unrelated question, run the following optional live experiment with an indexed collection and credentials.

```bash
python -m experiments.rag_smoke
```

The script prints answers and sources for manual inspection. It bypasses HTTP and has no automated quality assertions.


### Loading, Normalizing, and Chunking the Knowledge Base

From the repository root, with the environment activated:

```python
from pathlib import Path
from supportops.ingestion.chunker import chunk_documents_by_tokens
from supportops.ingestion.loader import load_documents
from supportops.ingestion.normalizer import normalize_document
from supportops.ingestion.tokenizer import count_tokens

documents = load_documents(Path("data/knowledge_base"))
normalized_documents = [normalize_document(document) for document in documents]

model = "text-embedding-3-small"
chunks = chunk_documents_by_tokens(
    normalized_documents,
    max_tokens=256,
    chunk_size=1000,
    chunk_overlap=100,
    model=model,
)

for chunk in chunks:
    print(
        chunk.chunk_id,
        chunk.source,
        chunk.start_char,
        chunk.end_char,
        count_tokens(chunk.content, model=model),
    )
```

Run this example in a Python session. The current sample knowledge base contains six documents. This example explicitly composes the loader, normalizer, and chunker in memory. None of these steps invokes the next automatically. Normalization returns new Document instances, and chunking preserves the input objects. Offsets refer to the normalized document text in this example. The original character-based chunker remains available as an evaluation baseline. Tokenization runs locally and requires no OpenAI API key; the first use of an uncached encoding may require downloading vocabulary data. This workflow does not generate embeddings or index a vector database.

### Generating Embeddings (Optional Live API Example)

The embedding adapter can be used independently of FastAPI. Set `OPENAI_API_KEY` in your local environment before running this example. Do not hard-code or commit credentials. Live API calls may incur charges.

```python
from openai import OpenAI

from supportops.embeddings.openai_provider import OpenAIEmbeddingProvider
from supportops.embeddings.provider import EmbeddingProvider

with OpenAI(timeout=30.0, max_retries=2) as client:
    provider: EmbeddingProvider = OpenAIEmbeddingProvider(client, batch_size=32)
    vectors = provider.embed_texts(["Reset password", "Refund policy"])
    print(provider.model, provider.dimensions)
    print(len(vectors), len(vectors[0]))
```

The example configures the SDK client explicitly; the adapter itself does not set timeout or retry policy. To embed prepared chunks, pass `[chunk.content for chunk in chunks]` to `embed_texts()` in the same order. The result is an ordered list of vectors, not persistent index records. This example has not been verified against the live API in the current review.

### Local Vector Storage (No API Key Required)

Use synthetic vectors to exercise the storage contract without network calls to an embedding provider. The following example uses a temporary directory and a distinct three-dimensional test collection; do not mix these vectors with a real embedding model's collection.

```python
from tempfile import TemporaryDirectory

import chromadb

from supportops.ingestion.models import Chunk
from supportops.storage.chroma_store import ChromaVectorStore

with TemporaryDirectory() as path:
    client = chromadb.PersistentClient(path=path)
    store = ChromaVectorStore(
        client=client,
        embedding_model="synthetic-demo",
        dimensions=3,
        collection_name="supportops_demo",
    )
    content = "Refund policy"
    chunk = Chunk(
        chunk_id="billing/refund.md::0",
        document_id="billing/refund.md",
        title="Refund Policy",
        source="billing/refund.md",
        category="billing",
        file_type="md",
        content=content,
        chunk_index=0,
        start_char=0,
        end_char=len(content),
    )
    store.upsert([chunk], [[1.0, 0.0, 0.0]])
    hits = store.query([1.0, 0.0, 0.0], top_k=1, category="billing")
    for hit in hits:
        print(hit.chunk.source, hit.distance, hit.chunk.content)
    print(store.count())
```

For an actual knowledge-base collection, use `chromadb.PersistentClient(path=".chroma")`, initialize `ChromaVectorStore` with `provider.model` and `provider.dimensions`, and pass chunks together with the ordered vectors produced by `provider.embed_texts([chunk.content for chunk in chunks])`. A live provider call requires credentials and may incur charges. The store does not generate vectors itself. Use the same model for query embeddings. The local `.chroma/` directory is excluded from Git. These examples describe manual composition; the CLI below also supports automated ingestion. The examples have not been independently executed in the current review. On Windows, a temporary persistent directory may require client resources to be released before cleanup; an ephemeral client is an alternative for a disposable demo.

### Indexing the Knowledge Base with the CLI

Run from the repository root with the virtual environment activated. Help requires no API key and does not instantiate external clients:

```bash
python -m supportops.cli --help
```

A real ingestion run requires an `OPENAI_API_KEY` in the process environment, network access, and a writable database directory. Live embedding requests can incur charges. Configure the key locally using your preferred secure environment mechanism; never commit it, paste it into logs, or put it in command examples with a real value.

```bash
python -m supportops.cli
python -m supportops.cli --root data/knowledge_base --db-path .chroma --collection supportops_knowledge_base --max-tokens 128 --chunk-size 1000 --chunk-overlap 100 --batch-size 16
```

| Argument | Default | Meaning |
|---|---|---|
| `--root` | `data/knowledge_base` | Directory of supported Markdown/TXT documents |
| `--db-path` | `.chroma` | Local persistent Chroma directory |
| `--collection` | `supportops_knowledge_base` | Collection name |
| `--max-tokens` | `256` | Per-chunk token budget (1–8191) |
| `--chunk-size` | `1000` | Maximum window size in characters (> 0) |
| `--chunk-overlap` | `100` | Requested overlap in characters (0 <= overlap < chunk size) |
| `--batch-size` | `32` | OpenAI embedding request batch size (1–32) |

The CLI creates an OpenAI client with a 30-second timeout and two SDK retries, constructs the embedding adapter and persistent Chroma store, then runs the pipeline. It reports processed documents, upserted chunks, deleted stale chunks, and total collection size. Exit codes are 0 for success, 1 for execution failure, and 2 for invalid parsed arguments or ingestion configuration. Help exits with code 0. Errors are written to stderr; progress and successful results go to stdout. Some invalid storage settings are reported as execution failures rather than argument errors.

Repeat the command with the same root, collection, and settings to re-index present documents. Existing IDs are overwritten without duplicate records; obsolete chunks for present documents are removed after successful upsert. Each run regenerates embeddings and may incur charges. Missing files are intentionally retained in the index. Use a separate collection for a different knowledge-base root or incompatible model; relative document IDs can collide between roots.

The following is an illustrative successful summary, not measured output from a live run:

```text
Ingestion completed successfully.
Documents processed: 6
Chunks upserted: 28
Stale chunks deleted: 0
Total indexed chunks: 28
```

The actual counts depend on the documents, configuration and previous collection contents. `total_chunks` includes existing records not processed in the current run. The project maintainer reported successful local release checks, including the live CLI smoke test; the example counts above are illustrative, not recorded measurements.

### Querying the Knowledge Base (Standalone Retrieval)

After indexing the fictional knowledge base with the CLI, use the same database path, collection name, embedding model, and dimensions for retrieval. Run this example in a Python session from the repository root. A valid `OPENAI_API_KEY` is required; live query embedding may incur charges.

```python
import chromadb
from openai import OpenAI

from supportops.embeddings.openai_provider import OpenAIEmbeddingProvider
from supportops.services.retrieval import RetrievalService
from supportops.storage.chroma_store import ChromaVectorStore

with OpenAI(timeout=30.0, max_retries=2) as client:
    provider = OpenAIEmbeddingProvider(client)
    store = ChromaVectorStore(
        client=chromadb.PersistentClient(path=".chroma"),
        embedding_model=provider.model,
        dimensions=provider.dimensions,
        collection_name="supportops_knowledge_base",
    )
    retrieval = RetrievalService(provider=provider, store=store)
    hits = retrieval.retrieve(
        "How can I reset my password?",
        top_k=5,
        category="account",
    )
    for hit in hits:
        print(hit.chunk.source, hit.distance, hit.chunk.content)
```

`category` is optional and uses an exact metadata match after trimming. The method returns `list[SearchHit]`, preserving the storage adapter's order, distances, text, and metadata. It does not generate an answer or call a generative LLM. A successful search may return an empty list; an operational failure raises `RetrievalError`. This example has not been independently executed against the live API during the Task 2.1 review.

### Building a Token-Budgeted Context

After obtaining `hits` from the standalone retrieval example above, pass them to the context builder. The builder itself does not make embedding, database, or generative API calls. The first use of an uncached tokenizer vocabulary may require network access.

```python
from supportops.context.builder import ContextBuilder

builder = ContextBuilder(model="gpt-4o-mini", max_tokens=2000)
context = builder.build(hits)

print(context.text)
print(context.token_count)
for hit in context.selected_hits:
    print(hit.chunk.chunk_id, hit.chunk.source, hit.distance)
```

The model argument selects the tokenizer, not the embedding model or an active generation client. `gpt-4o-mini` is an illustrative tokenizer selection, not a commitment to the final generation model. The budget applies only to the complete formatted context string. The result preserves selected hits and their metadata in input order; skipped and duplicate chunks are omitted. An empty input, or a budget too small to fit any candidate, produces empty text, an empty selected-hit list, and zero tokens. The builder does not generate a response or validate citations. The example is illustrative; the reviewed automated tests use synthetic hits and a real tokenizer.

### Building a Grounded Prompt

After obtaining `context` from the context construction example, build the provider-independent prompt. The builder makes no network requests.

```python
import json
from supportops.prompts.builder import PromptBuilder

prompt = PromptBuilder().build(
    query="How can I reset my password?",
    context=context,
)
print(prompt.developer_message)
print(json.loads(prompt.user_message))
```

The developer message is application-owned static policy. The user message contains a JSON object with `question`, `context`, and `allowed_sources`. Source identifiers are generated from the number of selected hits, not parsed from retrieved text. An empty context is valid and produces an empty allowed-source list. The LLM adapter maps these fields to separate message roles. The builder does not generate an answer, validate citations, or guarantee resistance to prompt injection.

### Generating an Answer (Standalone LLM Provider)

After building `prompt` in the previous example, pass it to the LLM adapter. Live generation requires a locally configured `OPENAI_API_KEY`, network access, and an available model; it may incur API charges. Do not commit credentials.

```python
from openai import OpenAI
from supportops.llm.openai_provider import OpenAILLMProvider

with OpenAI(timeout=30.0, max_retries=2) as client:
    provider = OpenAILLMProvider(
        client=client,
        model="gpt-4o-mini",
        max_output_tokens=512,
    )
    result = provider.generate(prompt)
    print(result.model_dump_json(indent=2))
```

The adapter returns an `LLMResult` with the generated answer, required answer status (`answered` or `abstained`), actual response model, response ID and optional token usage. Inline citations remain part of the answer string; downstream structural validation is handled by `CitationValidator` and `AnswerValidator`, not the generation adapter. The example is illustrative; model access and output depend on the API account and response. The client controls timeout and retry policy.

A separate manual smoke-test entry point composes synthetic SearchHit data, ContextBuilder, PromptBuilder and the real provider without invoking Chroma or embeddings:

```bash
python -m experiments.llm_smoke
```

The smoke script uses `gpt-4o-mini`, a 2000-token context budget, a 512-token output budget, a 30-second client timeout and zero SDK retries. It is intentionally outside the automated pytest suite. It exercises a real API request when run with credentials; it is not a benchmark or a guarantee of answer grounding.

### Filtering Retrieval Results and Validating Answers (Standalone)

A relevance filter is available after retrieval and before context construction:

```python
from supportops.retrieval.relevance import filter_relevant_hits

relevant_hits = filter_relevant_hits(hits, max_distance=0.4)
context = builder.build(relevant_hits)
```

The threshold in this example is illustrative, not a calibrated production setting. The filter preserves hit ordering and accepts distances equal to the threshold. Cosine distance is not a probability of answer correctness. A low distance does not establish that a chunk contains sufficient evidence.

Once a generation result and the exact context used for its prompt are available:

```python
from supportops.answers.validator import AnswerValidator

validator = AnswerValidator()
decision = validator.validate(result, context)
print(decision.model_dump())
```

For an accepted answer with valid `[Source 2]` and `[Source 1]` markers (in that order), the corresponding source strings retain those labels, for example `Source 2: billing/refund_policy.md` and `Source 1: account/password_reset.md`. Actual paths are resolved from the selected hits, not from LLM output. A repeated label is included only once.

For an empty final context the application can create an abstention without calling a generative model:

```python
if not context.selected_hits:
    decision = validator.abstain("no_context")
```

The examples isolate individual components. In the HTTP path, ChatService builds the prompt and validates the answer with the same context. It skips generation when no selected hits remain. Operational failures propagate to the HTTP layer.

### Running Tests

```bash
python -m pytest -v
python -m pytest tests/test_document_loader.py -v
python -m pytest tests/test_normalizer.py -v
python -m pytest tests/test_chunker.py -v
python -m pytest tests/test_tokenizer.py -v
python -m pytest tests/test_token_aware_chunker.py -v
python -m pytest tests/test_embedding_provider.py -v
python -m pytest tests/test_openai_embedding_provider.py -v
python -m pytest tests/test_chroma_store.py -v
python -m pytest tests/test_ingestion_pipeline.py -v
python -m pytest tests/test_cli.py -v
python -m pytest tests/test_persistence.py -v
python -m pytest tests/test_retrieval_service.py -v
python -m pytest tests/test_context_builder.py -v
python -m pytest tests/test_prompt_builder.py -v
python -m pytest tests/test_llm_provider.py -v
python -m pytest tests/test_openai_llm_provider.py -v
python -m pytest tests/test_relevance.py -v
python -m pytest tests/test_citation_validator.py -v
python -m pytest tests/test_answer_validator.py -v
```

The suite defines 873 cases across 27 modules. Run the HTTP integration suite separately with `python -m pytest tests/integration -v`.

```bash
python -m pytest tests/test_chat.py tests/test_chat_service.py tests/test_config.py tests/test_bootstrap.py -v
```

Loader tests use `tmp_path` and cover metadata, UTF-8, supported formats, invalid input, recursive traversal, deterministic ordering, stable identifiers, path containment, and fail-fast behavior. Normalization tests cover line endings, NFC, compatibility characters, whitespace and Markdown preservation, invalid input, idempotency, metadata preservation, and non-mutation. Normalization and chunking tests run without filesystem or network access. Chunking tests cover sliding windows, overlaps, final boundaries, parameter validation, offsets, nonblank content, metadata, stable identifiers, Unicode, immutability, multiple documents, and model invariants. Tokenizer and token-aware chunking tests exercise model mappings, empty and Unicode text, special-token-like text, token and character limits, shrinking windows, offsets, coverage, dynamic overlap, errors, stable identifiers, non-mutation, and batch behavior. They use real tiktoken encodings, which may require a first-use vocabulary download. Embedding tests use a deterministic fake and mocked OpenAI client with SDK response objects. They exercise input validation, batching, index ordering, vector dimensions, non-finite values, and error translation without making paid API calls. Chroma tests use real local ephemeral clients and unique collection names, plus a temporary persistent directory. They cover collection configuration, repeatable upsert, metadata, ranking and distances, filters, malformed records, invalid vectors, document-scoped IDs, deletion, and finite SearchHit distances. Synthetic three-dimensional vectors avoid external embedding API calls. Storage tests include a same-process reopen; the release suite additionally launches separate writer and reader subprocesses to verify fresh-process persistence. Additional storage tests spy on real Chroma operations with a small simulated batch limit and verify pre-write validation. Pipeline tests use a temporary knowledge base, real document preparation, real Chroma, a deterministic fake embedding provider and targeted fault injection. They cover configuration, provider compatibility, duplicate IDs, repeated ingestion, document growth and shrinkage, updates, preservation of missing files, empty and missing directories, normalized text retrieval, and failure recovery. Two release integration tests inject a failure into the second real Chroma upsert or deletion batch, assert the actual partially changed index, and verify successful reconciliation after a rerun. The separate persistence test uses sequential Python processes with a temporary database and synthetic vectors to verify the stored records, complete metadata, ranking, distances and filtering after process exit. CLI tests mock construction and execution dependencies, test help without credentials, argument validation, successful output and failure exit codes. The maintainer reported that the full release suite and quality checks passed; rerun the commands to verify your own checkout. The independent review inspected the source but did not execute the full suite.

Retrieval service tests use spec-constrained mocks and a deterministic fake embedding provider with real ephemeral Chroma. They cover dependency compatibility, input normalization and bounds, exact argument forwarding, preserved SearchHit order, exception chaining, skipped vector search after embedding failure, category filters, empty results, and top-k exceeding the collection size. The maintainer confirmed that local tests passed after Task 2.1.

Context builder tests define 57 cases (16 constructor, 15 result-model, 3 formatting, 10 token-budget, 5 deduplication/ranking, and 8 reliability/Unicode cases). They exercise strict types, tokenizer mapping, cross-field validation, exact source formatting, full-context token counts, exact and one-token-short budgets, oversized candidates, first-occurrence deduplication even after a skipped candidate, order preservation, input non-mutation, independent builds, and literal special-token-like content. No OpenAI API or Chroma client is used by these tests. The maintainer reports that local tests pass before each implementation commit; the 335-case suite is recorded as locally passed at Task 2.2.

Prompt builder tests define 40 cases (21 test functions): the original 38 cases from Task 2.3 plus two tests for the answer-status policy and preserved security boundaries. They verify static developer instructions, JSON structure and exact values, source numbering, empty context, and preservation of dynamic data, including malicious-looking text. These tests verify serialization and trust-boundary construction, not actual model compliance, semantic grounding, or injection resistance. They require neither an OpenAI API key nor Chroma. Local pytest is maintainer-reported as passed before implementation commits.

The LLM tests now define 183 cases across 58 test functions: 85 in `tests/test_llm_provider.py` (23 functions) and 98 in `tests/test_openai_llm_provider.py` (35 functions). Task 2.5 adds 39 cases to the earlier 144-case LLM suite, including status requirements, schema enum validation, status propagation, and distinction between application abstention and SDK refusal. They verify strict generated-answer and metadata contracts, token-count consistency, structural provider compatibility, exception inheritance, constructor validation, request roles and schema, successful response mapping, optional usage, reasoning items, refusals, incomplete and non-completed states, unsupported tool calls, assistant message shape, malformed JSON, invalid metadata and token usage, and exception chaining. The adapter tests use a client with a dummy key, patched `responses.create`, and synthetic SDK response objects; no paid API requests are made. A single mocked method call verifies the adapter does not add its own retry loop, not the number of actual HTTP attempts. These tests establish contract and orchestration behavior, not factual answer quality or model-level injection resistance.

The Task 2.5 tests additionally define 93 cases across three new test modules: 21 relevance-filter cases (11 functions), 45 citation-validator cases (17 functions), and 27 answer-validator/model cases (15 functions). They cover finite and inclusive thresholds, ordering and non-mutation, valid and malformed markers, unknown and unselected references, repeated labels, selected-hit mapping, Unicode, fail-closed behavior, reason priority, fixed abstention without LLM output, and cross-field decision invariants. These modules use synthetic hits and results without external API calls or a Chroma client. With the 41 additional cases in updated LLM and prompt tests, Task 2.5 increases the suite from 517 to 651 defined cases.

### Release Verification (Stage 1 / v0.2.0)

| Check | Stage 1 result |
|---|---|
| Full pytest suite (242 defined cases) | Passed, maintainer-reported |
| Ruff lint and formatting, mypy, pip check | Passed, maintainer-reported |
| Fresh virtual environment installation and package version | Passed, maintainer-reported |
| Live CLI smoke test with fictional documents | Passed, maintainer-reported |
| Failure recovery and cross-process persistence tests | Implemented and source-reviewed; included in the reported full-suite pass |

The three new release tests are in `tests/test_ingestion_pipeline.py` and `tests/test_persistence.py`. Automated tests use local Chroma and synthetic or mocked embeddings rather than paid API requests. The first use of uncached tokenizer vocabulary may require network access. The persistence test verifies orderly process exit and reopening, not crash durability or concurrent writers. The failure tests cover specific injected failures before the second storage operation; they do not prove atomicity or recovery from every possible failure.

For a clean-environment check, create a separate virtual environment, install the project with `python -m pip install -e ".[dev]"`, and run the checks below. Verify the installed version with `python -c "from importlib.metadata import version; print(version('supportops-rag-agent'))"`. For a live smoke test, run the CLI using a fresh directory under `.chroma/` with a locally configured API key. Do not commit credentials or the generated index. Dependency locking remains a later production-readiness task.

### Task 2.1 Verification

| Check | Result |
|---|---|
| Merged source and test review (`7d372a1`) | Passed |
| Local pytest suite (278 defined cases) | Passed, maintainer-reported |
| Ruff lint/format, mypy and pip check | Passed, maintainer-reported |

### Task 2.2 Verification

| Check | Result |
|---|---|
| Merged source and test review (PR #18, `28b5f02`) | Passed |
| Local pytest suite (335 defined cases) | Passed, maintainer-verified |
| Ruff lint/format, mypy and pip check | Passed, maintainer-reported |
| GitHub Actions | Not configured; no independent CI result |

### Task 2.3 Verification

| Check | Result |
|---|---|
| Source and test review (PR #19, `cc4c874`) | Passed |
| Local pytest suite (373 defined cases) | Passed, maintainer-reported |
| Independent full-suite execution / CI | Not performed in this review |
| Ruff lint/format, mypy and pip check | Passed, maintainer-reported |

### Task 2.4 Verification

| Check | Result |
|---|---|
| Source and test review (PR #20, `7245da8`) | Passed |
| Local pytest suite (517 defined cases) | Passed, maintainer-reported |
| Ruff lint | Passed, maintainer-reported |
| Ruff formatting check | Passed, maintainer-reported |
| mypy | Passed, maintainer-reported |
| pip check | Passed, maintainer-reported |
| Merge into dev | Verified |
| Stable main tree matches v0.2.0 | Verified |
| Manual live LLM smoke test | Implemented as a separate experiment |

### Task 2.5 Verification

| Check | Result |
|---|---|
| Source and test review (PR #21, `815d6dc`) | Passed |
| Local pytest suite (651 defined cases) | Passed, maintainer-reported |
| Ruff lint and formatting checks | Passed, maintainer-reported |
| mypy and pip check | Passed, maintainer-reported |
| Merge into dev | Verified |
| Stable main tree matches v0.2.0 | Verified |
| Independent GitHub Actions run | No run recorded for the merge commit; CI remains planned |

### Task 2.6 Verification

[PR #22](https://github.com/JesseJestem/SupportOps-RAG-Agent/pull/22) merged into `dev` at `0b87171`. The maintainer reported passing local pytest, Ruff, mypy and pip checks. The local Uvicorn log shows successful startup and HTTP 200 for a chat request.

| Test module | Functions | Defined cases | Main checks |
|---|---:|---:|---|
| `test_chat_service.py` | 30 | 53 | Ordering, token budget, early exit, citations, failure propagation and recovery |
| `test_chat.py` | 15 | 34 | Request validation, public responses, errors, dependency overrides and lifespan |
| `test_config.py` | 20 | 95 | Defaults, type and range constraints, immutability and key isolation |
| `test_bootstrap.py` | 25 | 31 | Shared clients, component wiring and cleanup after partial initialization |
| Total | 90 | 213 | Includes parametrized cases |

The full suite grew from 651 to 844 defined cases (+193). Counts come from test definitions and parametrization. Live experiments are separate.

### Task 2.7 — HTTP integration tests

[PR #23](https://github.com/JesseJestem/SupportOps-RAG-Agent/pull/23) adds 29 cases. The route-level refusal test replaces a parametrized 502 expectation, keeping the previous HTTP case count unchanged.

| Module | Cases | What it verifies |
|---|---:|---|
| `test_rag_pipeline.py` | 18 | Topic routing, Japanese input, top-k, budget selection, source labels, deduplication and abstention |
| `test_rag_failures.py` | 9 | Input validation, retrieval and generation failures, refusal, error redaction and recovery |
| `test_rag_concurrency.py` | 2 | Overlapping requests on one service, isolated answers, one failed request and a successful follow-up |

Each test uses an isolated persistent Chroma database under `tmp_path`. The application factory supplies a real ChatService with deterministic embedding and generation providers. The fixtures remove the API key, insert synthetic chunks directly and inspect the actual prompts. A two-party barrier forces both generation calls to overlap. The suite exercises the in-process HTTP path. Live provider behavior, ingestion from files, load capacity and semantic answer quality require separate checks.

### Code Quality Checks

```bash
python -m pip check
python -m ruff check .
python -m ruff format --check .
python -m mypy src tests experiments
python -m pytest -v
```

Use `python -m ruff format .` to format files and review changes before committing.

### Concurrency Experiment

Start the standalone experiment with one Uvicorn worker:

```bash
python -m uvicorn experiments.async_demo:app --port 8001 --workers 1
```

In another activated terminal:

```bash
python -m experiments.benchmark
```

The benchmark sends five concurrent requests per endpoint, checks HTTP 200, and measures wall-clock time. Endpoint groups run sequentially, and each request simulates two seconds of waiting.

| Endpoint | Execution model | Expected | Previous review measurement |
|---|---|---:|---:|
| `/sync` | Synchronous, worker thread pool | ~2 s | 2.02 s |
| `/async-blocking` | Blocking sleep on event loop | ~10 s | 10.01 s |
| `/async-nonblocking` | Non-blocking asyncio sleep | ~2 s | 2.00 s |
| `/async-thread` | Blocking sleep offloaded to thread | ~2 s | 2.01 s |

These historical measurements were recorded in a Linux review reproduction using Python 3.13.5, FastAPI 0.128.2, Uvicorn 0.48.0, and httpx 0.28.1 substituted for httpx2. They are illustrative, not production load-test results. The experiment is separate from the main application.

## Project Structure

```text
SupportOps-RAG-Agent/
├── data/
│   └── knowledge_base/
│       ├── account/
│       │   ├── password_reset.md
│       │   └── two_factor_auth.md
│       ├── billing/
│       │   ├── refund_policy.md
│       │   └── subscription_plans.md
│       └── troubleshooting/
│           ├── api_errors.txt
│           └── login_issues.txt
├── experiments/
│   ├── __init__.py
│   ├── async_demo.py
│   ├── benchmark.py
│   ├── llm_smoke.py
│   └── rag_smoke.py
├── src/supportops/
│   ├── __init__.py
│   ├── main.py
│   ├── bootstrap.py
│   ├── config.py
│   ├── cli.py
│   ├── schemas.py
│   ├── api/
│   │   ├── __init__.py
│   │   ├── chat.py
│   │   ├── dependencies.py
│   │   └── health.py
│   ├── answers/
│   │   ├── __init__.py
│   │   ├── models.py
│   │   └── validator.py
│   ├── citations/
│   │   ├── __init__.py
│   │   └── validator.py
│   ├── retrieval/
│   │   ├── __init__.py
│   │   └── relevance.py
│   ├── llm/
│   │   ├── __init__.py
│   │   ├── exceptions.py
│   │   ├── models.py
│   │   ├── openai_provider.py
│   │   └── provider.py
│   ├── prompts/
│   │   ├── __init__.py
│   │   ├── builder.py
│   │   ├── instructions.py
│   │   └── models.py
│   ├── context/
│   │   ├── __init__.py
│   │   ├── builder.py
│   │   └── models.py
│   ├── services/
│   │   ├── __init__.py
│   │   ├── chat.py
│   │   ├── exceptions.py
│   │   └── retrieval.py
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── chunker.py
│   │   ├── exceptions.py
│   │   ├── loader.py
│   │   ├── models.py
│   │   ├── normalizer.py
│   │   ├── pipeline.py
│   │   └── tokenizer.py
│   ├── embeddings/
│   │   ├── __init__.py
│   │   ├── exceptions.py
│   │   ├── openai_provider.py
│   │   └── provider.py
│   └── storage/
│       ├── __init__.py
│       ├── chroma_store.py
│       ├── models.py
│       └── protocols.py
├── tests/
│   ├── integration/
│   │   ├── __init__.py
│   │   ├── conftest.py
│   │   ├── fakes.py
│   │   ├── test_rag_concurrency.py
│   │   ├── test_rag_failures.py
│   │   └── test_rag_pipeline.py
│   ├── conftest.py
│   ├── test_answer_validator.py
│   ├── test_citation_validator.py
│   ├── test_relevance.py
│   ├── test_bootstrap.py
│   ├── test_config.py
│   ├── test_chat.py
│   ├── test_chat_service.py
│   ├── test_chroma_store.py
│   ├── test_chunker.py
│   ├── test_cli.py
│   ├── test_context_builder.py
│   ├── test_prompt_builder.py
│   ├── test_document_loader.py
│   ├── test_embedding_provider.py
│   ├── test_health.py
│   ├── test_ingestion_pipeline.py
│   ├── test_llm_provider.py
│   ├── test_normalizer.py
│   ├── test_openai_embedding_provider.py
│   ├── test_openai_llm_provider.py
│   ├── test_persistence.py
│   ├── test_retrieval_service.py
│   ├── test_token_aware_chunker.py
│   └── test_tokenizer.py
├── .gitignore
├── LICENSE
├── PROGRESS.md
├── README.md
└── pyproject.toml
```

The API layer handles HTTP contracts and routing. The service layer contains application logic. The ingestion package is independent of FastAPI; its pipeline depends on the embedding provider contract and the concrete storage adapter, not the OpenAI SDK. The CLI is the composition root for the real provider and Chroma client. The embeddings package defines a provider contract, an OpenAI adapter, and application-level exceptions. The storage package wraps Chroma and defines typed search hits and a read-only search protocol; it does not depend on OpenAI or FastAPI. RetrievalService uses the embedding and search protocols to orchestrate standalone query retrieval. The context package validates and formats selected SearchHit objects using the existing tokenizer without calling external AI or storage APIs. The prompts package constructs separate static policy and serialized dynamic data. The llm package defines provider-independent generation contracts and errors plus a concrete Responses API adapter that validates generated content and API metadata. Experiments are isolated from the application.

## System Architecture

### Current API

```mermaid
flowchart TD
    Client[HTTP Client] --> API[FastAPI]
    API --> Health[Health router]
    API --> Chat[Chat router]
    Chat --> Validation[ChatRequest validation]
    Validation --> Handler[Chat endpoint]
    Provider[get_chat_service] --> Handler
    Handler --> Service[ChatService]
    Service --> Search[Retrieve and filter]
    Search --> Context[Build context]
    Context --> Check{Selected hits?}
    Check -->|No| Abstain[Safe fallback]
    Check -->|Yes| Generate[Build prompt and generate]
    Generate --> Validate[Validate answer and citations]
    Validate --> Response[ChatResponse]
    Abstain --> Response
    Service -. Operational errors .-> Errors[HTTP 502 or 503]
```

### Chat orchestration and runtime configuration (Task 2.6)

`create_app(config=None, *, service_factory=build_chat_service)` creates the FastAPI application. Its lifespan enters the service factory context, stores one service on `app.state` and removes the reference at shutdown. Tests inject a factory that supplies a mock service without creating production clients.

`build_chat_service` assembles the dependencies. Both providers share an OpenAI client. The persistent Chroma store uses the embedding provider's dimensions and model. The context builder uses the generation model's tokenizer. An `ExitStack` releases registered resources on shutdown or initialization failure, including Chroma when the client exposes a callable `close` method.

`get_chat_service` supplies the shared service to the synchronous route. Each call to `generate_answer` keeps results, context, prompt and decisions in local variables. Only `answer` and `sources` cross the public response boundary.

| AppConfig field | Default | Use |
|---|---|---|
| `chroma_path` | `.chroma` | Persistent index directory |
| `collection_name` | `supportops_knowledge_base` | Match the ingestion collection |
| `embedding_model` | `text-embedding-3-small` | Checked against the supported provider at startup |
| `llm_model` | `gpt-4o-mini` | Generation and context tokenizer |
| `max_context_tokens` | 2000 | Formatted retrieval context budget |
| `max_output_tokens` | 512 | Generation output limit |
| `max_distance` | 0.6 | Inclusive cosine-distance cutoff, pending calibration |
| `timeout` | 30.0 | SDK timeout in seconds |
| `max_retries` | 2 | SDK retry limit |

Pass a validated, frozen `AppConfig` to `create_app` for programmatic overrides. The default entry point uses the values above. The OpenAI client reads credentials separately. The SDK timeout applies to provider operations and does not impose a total HTTP request deadline.

### Current document preparation

```mermaid
flowchart TD
    KB[Markdown and TXT knowledge base] --> Scan[Recursive discovery and sorting]
    Scan --> Filter[Supported regular files]
    Filter --> Validate[Resolve and validate path]
    Validate --> Read[Read UTF-8 text]
    Read --> Metadata[Extract relative source and metadata]
    Metadata --> Model[Pydantic Document validation]
    Model --> Result[List of Document objects]
    Result --> Normalize[Explicit call to normalize_document]
    Normalize --> Text[LF line endings and NFC]
    Text --> Trim[Remove outer blank lines]
    Trim --> ValidateAgain[Pydantic revalidation]
    ValidateAgain --> Normalized[New normalized Document objects]
    Normalized --> Baseline[Character-based chunker]
    Normalized --> Chunker[Token-aware chunker]
    Chunker --> Tokenizer[Model-specific token counting]
    Tokenizer --> Decision{Within token budget}
    Decision -->|No| Shrink[Shrink character window or raise error]
    Shrink --> Tokenizer
    Decision -->|Yes| ChunkModel[Pydantic Chunk validation and metadata]
    Baseline --> ChunkModel
    ChunkModel --> Output[List of Chunk objects]
```

The loader, normalizer, tokenizer, and both chunking strategies are independently callable. This diagram shows the independently callable document-preparation steps used by the ingestion pipeline; they are not exposed through an HTTP endpoint.

### Document contract

| Field | Meaning |
|---|---|
| `document_id` | Stable relative-path identifier |
| `title` | Filename-derived title |
| `content` | Decoded document text |
| `source` | Knowledge-base-relative POSIX path |
| `category` | First relative directory, or `general` for root-level files |
| `file_type` | `md` or `txt` |

The loader resolves paths and rejects resolved file locations outside the knowledge-base root. It preserves Markdown structure and validates nonblank content without stripping it. Python text-mode reading may normalize line endings. Unsupported files are skipped in recursive loading; direct loading rejects unsupported formats. Missing paths, invalid root directories, invalid UTF-8, and empty supported documents raise errors. Renaming a file changes its identifier.

### Text normalization contract

| Function | Behavior |
|---|---|
| `normalize_text(text: str) -> str` | Converts CRLF and CR to LF, applies Unicode NFC, removes outer blank lines, and rejects empty or whitespace-only content. |
| `normalize_document(document: Document) -> Document` | Normalizes content, preserves all metadata, and creates a new validated Document without mutating the original. |

The normalizer deliberately preserves internal blank lines, indentation, tabs, and significant trailing spaces. NFC preserves compatibility distinctions rather than applying NFKC transformations. Text normalization is deterministic and idempotent: for valid input, applying it twice produces the same text as applying it once. It does not read files, access external services, or parse Markdown into a structural representation.

`normalize_document()` uses `model_dump()` and `Document.model_validate()` to construct and validate the new model. This avoids relying on unvalidated updates through `model_copy(update=...)`.

Boundary trimming uses two indices and a single slice instead of repeatedly removing the first list element. This avoids quadratic list-shifting cost while preserving the normalization contract.

### Chunking contract

| Function | Behavior |
|---|---|
| `chunk_document(document, chunk_size=500, chunk_overlap=100)` | Returns ordered, validated chunks for one document. |
| `chunk_documents(documents, chunk_size=500, chunk_overlap=100)` | Returns a flat list of chunks in document order; validates parameters even for an empty input list. |

The baseline uses Python string slicing (Unicode code points, not bytes or tokens). The chunk size must be positive and overlap must satisfy `0 <= chunk_overlap < chunk_size`. Invalid numeric ranges raise `ValueError`. The step equals `chunk_size - chunk_overlap`. Whitespace-only windows are skipped without stripping stored content; iteration stops when a window reaches the end of the document, avoiding redundant trailing windows.

| Chunk field | Meaning |
|---|---|
| `chunk_id` | Deterministic identifier: `<document_id>::<chunk_index>` |
| `document_id` | Parent document identifier |
| `title`, `source`, `category`, `file_type` | Metadata copied from the parent document |
| `content` | Nonblank, unmodified text slice |
| `chunk_index` | Zero-based sequential index among emitted chunks of the document |
| `start_char` | Inclusive offset into the input document content |
| `end_char` | Exclusive offset into the input document content |

The model requires strict nonnegative integer offsets and indices, `end_char > start_char`, and `len(content) == end_char - start_char`. The chunker preserves metadata and does not mutate its input. It emits identical results for unchanged content and settings. All non-whitespace characters are covered; whitespace-only gaps may be omitted. Offsets refer to the input text at the time of chunking, not necessarily the original file before normalization.

For example, splitting `ABCDEFGHIJKLMNOPQRST` with size 8 and overlap 3 yields:

| Index | Content | Start | End (exclusive) |
|---:|---|---:|---:|
| 0 | `ABCDEFGH` | 0 | 8 |
| 1 | `FGHIJKLM` | 5 | 13 |
| 2 | `KLMNOPQR` | 10 | 18 |
| 3 | `PQRST` | 15 | 20 |

For a document of length N, chunk size S, overlap O, and step D = S - O, the number of visited windows is K = 1 + ceil(max(0, N - S) / D) for nonempty input. The algorithm processes the sliced text of each window, not just one constant-time operation per window. Assuming bounded metadata and integer parameters, time and worst-case output space are O(K * min(S, N)); overlapping text increases both costs. Fixed settings yield linear scaling with document length. Chunking is a baseline, not a claim of optimal retrieval quality.

### Tokenization and token-aware chunking contract

| Function | Behavior |
|---|---|
| `get_encoding(model="text-embedding-3-small")` | Resolves a model-specific tiktoken encoding; unmapped model names raise `KeyError`. |
| `count_tokens(text, model="text-embedding-3-small")` | Counts ordinary-text tokens using `encode_ordinary()`; empty text returns zero for a valid model mapping. |
| `chunk_document_by_tokens(document, max_tokens=256, chunk_size=1000, chunk_overlap=100, model="text-embedding-3-small")` | Returns ordered chunks satisfying both the configured token budget and maximum character-window size. |
| `chunk_documents_by_tokens(documents, ...)` | Reuses the single-document implementation and returns a flat list in input order; validates parameters and the model mapping even for an empty batch. |

The default embedding-model tokenizer is `cl100k_base`. The `model` parameter controls encoding selection, not an API call or a guarantee of model availability. The implementation uses [tiktoken](https://github.com/openai/tiktoken) and treats special-token-like strings as ordinary text. See the [OpenAI token counting guide](https://developers.openai.com/cookbook/examples/how_to_count_tokens_with_tiktoken) for encoding details.

The token-aware chunker starts with a bounded character window. If its independently encoded text exceeds `max_tokens`, the window is repeatedly halved until it fits. If a one-code-point window still exceeds the budget, the function raises `ValueError`. This conservative strategy does not search for a maximal feasible prefix; BPE token counts need not be monotonic as characters are added.

For an accepted window of length L, actual overlap is `min(chunk_overlap, L // 2)` and the next step is `L - actual_overlap`. For positive L this step is always positive and no larger than L, guaranteeing progress and contiguous window coverage. Whitespace-only windows are omitted, while all non-whitespace positions are covered on successful completion. The loop stops when the accepted window reaches the end of the document.

Character slicing avoids decoding incomplete token byte sequences and preserves the existing `Chunk` model, exact input-text offsets, metadata, and deterministic IDs. Both the original character-based and token-aware methods use the same identifier format; do not mix different chunking configurations in the same index without an explicit replacement or namespace strategy.

`max_tokens` must be positive; `chunk_size` and `chunk_overlap` retain the baseline range constraints. These internal settings are type-annotated, not strictly runtime type-validated. The budget is a configured local text-token limit, not a check against the embedding API's model-specific maximum or total batch limits. The OpenAI adapter enforces its own conservative per-input limit and batch-size limit at the provider boundary.

Each shrink loop performs at most logarithmically many reductions in the initial character-window size. Repeated encoding can increase CPU work, especially with short accepted windows or large documents; actual throughput should be measured before further optimization. No embedding API calls occur during tokenization or chunking.

### Embedding provider architecture

```mermaid
flowchart TD
    Caller[Caller or ingestion pipeline] --> Port[EmbeddingProvider protocol]
    Adapter[OpenAIEmbeddingProvider] -. implements .-> Port
    Fake[FakeEmbeddingProvider in tests] -. implements .-> Port
    Client[Injected OpenAI client] --> Adapter
    Adapter --> Input[Validate all input texts]
    Input --> Batch[Split into batches]
    Batch --> SDK[OpenAI embeddings.create]
    SDK --> Validate[Validate count, indices, dimensions and finite values]
    Validate --> Ordered[Restore input order and concatenate vectors]
```

The protocol is independent of the SDK and uses structural subtyping. The adapter receives its client through constructor injection, implements the protocol without explicit inheritance, and translates OpenAI API errors into application-level exceptions. The fake provider exists in tests only and does not model semantic similarity.

### Embedding provider contract

| Member | Behavior |
|---|---|
| `model: str` | Read-only model identifier (`text-embedding-3-small` in the OpenAI adapter). |
| `dimensions: int` | Read-only output dimension (1536 in the OpenAI adapter). |
| `embed_text(text: str) -> list[float]` | Embeds one text using the batch method. |
| `embed_texts(texts: list[str]) -> list[list[float]]` | Embeds texts in batches and returns vectors in input order. |

| Adapter configuration | Value |
|---|---|
| Model | `text-embedding-3-small` |
| Dimensions | 1536 (model default, validated in responses) |
| Maximum tokens per input | 8191 (conservative application limit) |
| Batch size | 1–32; default 32 |
| Maximum tokens per full batch | 262,112 under the per-input limit |
| Encoding format | `float` |
| Timeout and retries | Controlled by the injected SDK client |

All input texts are checked for nonblank content and the configured model-specific token limit before the first API call. Invalid inputs and batch-size ranges raise `ValueError`. Empty batches return an empty list without contacting OpenAI. Accepted text is passed unchanged; truncation belongs to the chunker.

For each API response, the adapter validates the number of returned vectors, index range and uniqueness, expected dimensionality, and finite coordinates. It uses an index-to-vector mapping to restore the input order. Validation takes O(B * D) time for B vectors of dimension D, with O(B) auxiliary mapping space excluding vector data. A failed batch raises an exception rather than returning a partial list. Previously completed remote requests may still incur costs.

`EmbeddingRequestError` wraps SDK `APIError` exceptions using exception chaining. `EmbeddingResponseError` identifies invalid embedding data detected by the adapter. Both inherit from the shared `EmbeddingError` base. The adapter assumes the SDK supplies typed response objects; deeper schema validation is deferred, and the vector store rejects zero vectors before indexing or querying. See the [OpenAI embeddings guide](https://developers.openai.com/api/docs/guides/embeddings) and [Python SDK](https://github.com/openai/openai-python).

### Current vector storage architecture

```mermaid
flowchart TD
    Chunks[Prepared chunks] --> Store[ChromaVectorStore]
    Vectors[Ordered embeddings] --> Store
    Client[Injected Chroma client] --> Store
    Store --> Validate[Validate IDs, counts, dimensions and vectors]
    Validate --> Map[Map IDs, documents, embeddings and metadata]
    Map --> Batches[Write batches within client limit]
    Batches --> Collection[(Chroma cosine collection)]
    Query[Compatible query embedding] --> Store
    Store --> Search[Vector query with optional category filter]
    Search --> Collection
    Collection --> Rebuild[Reconstruct and validate Chunk]
    Rebuild --> Hits[Ordered SearchHit results]
```

The store accepts a `ClientAPI` instance. The caller can choose a local persistent or ephemeral client. The default collection is `supportops_knowledge_base`. The constructor creates or opens it with `embedding_function=None`, HNSW cosine configuration, and metadata keys `embedding_model` and `dimensions`. On reopening it checks those actual stored metadata values and the distance metric, rather than assuming the requested settings were applied. Model identity is a caller-supplied compatibility contract, not a property inferable from vector coordinates.

### Vector store contract

| Member | Behavior |
|---|---|
| `upsert(chunks, embeddings) -> None` | Inserts or updates records by stable chunk ID; validates input counts, duplicate IDs, vector dimensions, finite values, and nonzero vectors before writing. Both empty lists are a no-op. Writes are split using the maximum batch size reported by the client. |
| `count() -> int` | Returns the number of collection records. |
| `embedding_model: str`, `dimensions: int` | Read-only compatibility properties used by the ingestion pipeline. |
| `query(embedding, top_k=5, category=None) -> list[SearchHit]` | Searches by a supplied vector using cosine distance and optional exact category metadata filter. Validates a positive integer top-k and vector; returns no hits for an empty collection. |
| `get_chunk_ids(document_id) -> list[str]` | Retrieves IDs via parent document metadata; order is not guaranteed. |
| `delete_chunks(chunk_ids) -> None` | Deletes selected IDs in client-limited batches; an empty list is a no-op. |

Each record stores `chunk_id` as its Chroma ID, `content` as document text, a supplied embedding, and the eight metadata fields `document_id`, `title`, `source`, `category`, `file_type`, `chunk_index`, `start_char`, and `end_char`. A query retrieves document text, metadata, and distances. The adapter verifies the single-query response shape, uses `zip(..., strict=True)` to detect misaligned result lengths, reconstructs each `Chunk` through Pydantic, and returns `SearchHit(chunk: Chunk, distance: FiniteFloat)` in Chroma's returned order.

Cosine distance is `1 - cosine_similarity`: smaller is closer; it is not a probability or calibrated confidence. Floating-point comparisons in tests use tolerances. Local Chroma uses HNSW approximate nearest-neighbor indexing with buffering for recent records. The small ranking fixtures verify basic retrieval behavior, not ANN recall or performance at scale.

Repeated upsert of the same IDs replaces those records without duplicates, but the store itself does not infer which chunks are obsolete. The ingestion pipeline now removes stale IDs for documents present in the input. Both upsert and delete are batched using `client.get_max_batch_size()`; all embeddings and duplicate IDs are validated before the first write batch. Missing documents and model migration remain explicit lifecycle operations. Model changes require a new compatible collection and re-embedding rather than mixing vector spaces. Validation before the write does not guarantee atomicity across multiple storage calls or external API operations. See the [Chroma collections guide](https://cookbook.chromadb.dev/core/collections/), [configuration](https://cookbook.chromadb.dev/core/configuration/), and [system constraints](https://cookbook.chromadb.dev/core/system_constraints/).

### Ingestion pipeline and CLI architecture

```mermaid
flowchart TD
    CLI[CLI / composition root] --> Config[IngestionConfig]
    CLI --> Provider[OpenAI embedding adapter]
    CLI --> Store[Persistent Chroma store]
    Config --> Pipeline[IngestionPipeline]
    Provider --> Pipeline
    Store --> Pipeline
    Pipeline --> Load[Load all supported documents]
    Load --> Unique[Validate unique document IDs]
    Unique --> Next{Next document?}
    Next -->|Yes| Normalize[Normalize and chunk]
    Normalize --> Embed[Generate all document embeddings]
    Embed --> Lookup[Read existing IDs and compute stale IDs]
    Lookup --> Upsert[Upsert in storage batches]
    Upsert --> Delete[Delete stale IDs after successful upsert]
    Delete --> Counters[Update counters]
    Counters --> Next
    Next -->|No| Result[Return IngestionResult with collection count]
```

The pipeline constructor checks both `provider.model == store.embedding_model` and `provider.dimensions == store.dimensions`. It accepts the provider protocol, the Chroma adapter and an `IngestionConfig`; only the CLI constructs the external clients. The loader discovers and reads all documents before indexing; chunks and embeddings are processed one document at a time. The provider's model selects the tokenizer. This assumes the provider exposes a model mapped by tiktoken; support for arbitrary tokenizers is deferred.

| Configuration | Default | Contract |
|---|---|---|
| `max_tokens` | 256 | Strict integer, 1–8191 |
| `chunk_size` | 1000 | Strict positive integer (`gt=0`) |
| `chunk_overlap` | 100 | Strict nonnegative integer, less than chunk size |

The configuration explicitly enforces a positive `chunk_size` and checks that `chunk_overlap` is smaller than `chunk_size`; both constraints are strict and the validation message matches the condition.

| Result field | Meaning |
|---|---|
| `documents_processed` | Successfully processed documents |
| `chunks_upserted` | Number of chunks submitted for successful insert/update, not newly inserted records only |
| `stale_chunks_deleted` | Number of obsolete IDs submitted for successful deletion |
| `total_chunks` | Total records in the collection, including documents outside the current input |

All result fields are strict nonnegative integers. For a present document, stale IDs are computed as `set(existing_ids) - new_ids` and sorted before deletion. A successfully repeated run converges on the same chunk IDs and current text for those documents. It does not guarantee identical embedding values across remote calls or avoid API charges.

| Failure stage | Behavior |
|---|---|
| Loading or duplicate document IDs | Fail before writes; loader and duplicate errors propagate directly |
| Normalization, chunking, embedding or existing-ID lookup | Raise `IngestionError` with stage and document ID; do not write the failing document |
| Upsert | Raise `IngestionError`; skip stale-ID deletion; earlier write batches may already be committed |
| Stale-ID deletion | Raise `IngestionError`; new records remain and obsolete records may remain |
| Final collection count | Error propagates directly; completed writes remain |

The pipeline preserves exception causes using `raise ... from exc` and stops at the first failure. Previously processed documents are not rolled back. No transaction spans external API calls, storage batches and deletion. Retry the complete ingestion after correcting the error to reconcile present documents. Concurrent writers, crash-safe versioned updates, content-hash skipping, missing-file pruning and automatic rollback are deferred.

### Current query retrieval architecture (Task 2.1)

```mermaid
flowchart TD
    Query[User query] --> Service[RetrievalService]
    Service --> Validate[Validate and trim input]
    Validate --> Provider[EmbeddingProvider protocol]
    Provider --> Vector[Query embedding]
    Vector --> Search[VectorSearchStore protocol]
    Search --> DB[(Chroma collection)]
    DB --> Hits[Ordered SearchHit results]
    Provider -. EmbeddingError .-> Failure[RetrievalError]
    Search -. Search failure .-> Failure
```

`RetrievalService` is a synchronous application service independent of FastAPI, the OpenAI SDK, and concrete Chroma storage. Its constructor accepts `EmbeddingProvider` and the read-only `VectorSearchStore` protocol. It verifies that both the model identifier and embedding dimensions match before performing any retrieval operation. `ChromaVectorStore` already structurally satisfies the protocol, so its implementation remains unchanged.

| Member | Contract |
|---|---|
| `VectorSearchStore.embedding_model` | Read-only model identifier (`str`) |
| `VectorSearchStore.dimensions` | Read-only embedding dimensions (`int`) |
| `VectorSearchStore.query(embedding, top_k=5, category=None)` | Returns `list[SearchHit]` |
| `RetrievalService.retrieve(query, top_k=5, category=None)` | Validates input, generates one query embedding, forwards search arguments, and returns ordered hits |

| Parameter | Validation |
|---|---|
| `query` | String; trim surrounding whitespace; 1–2000 characters |
| `top_k` | Integer excluding `bool`; 1–20 inclusive; default 5 |
| `category` | `None` or a nonblank string after trimming; default `None` |

All service input validation occurs before the embedding call. The embedding adapter remains responsible for its own token limit; the vector store validates vector dimensions, finite values, and nonzero vectors. Retrieval preserves the store's returned order and does not apply a relevance threshold, reranking, or deduplication. `top_k` is a maximum result count, not a relevance guarantee.

| Outcome | Behavior |
|---|---|
| Incompatible model/dimensions or invalid service input | `ValueError` |
| Provider input validation failure | Original `ValueError` propagates |
| `EmbeddingError` from the embedding provider | `RetrievalError` with the embedding failure as `__cause__`; no vector search |
| Exception raised by `store.query()` | `RetrievalError` with the original search exception as `__cause__` |
| Successful search with no matches | Empty list, not an exception |

The narrower search protocol separates retrieval from ingestion writes and permits different adapters or test doubles without changing application logic, provided they preserve the contract. The service does not perform a separate collection count before embedding, so an empty collection can still incur an embedding request.

### Current context construction architecture (Task 2.2)

```mermaid
flowchart TD
    Hits[Ordered SearchHit results] --> Builder[ContextBuilder]
    Model[Tokenizer model and max_tokens] --> Builder
    Builder --> Next{Next hit?}
    Next -->|Yes| Seen{Previously seen chunk ID?}
    Seen -->|Yes| Next
    Seen -->|No| Format[Record ID and format candidate block]
    Format --> Count[Count tokens in full candidate context]
    Count --> Fits{Within token budget?}
    Fits -->|No| Next
    Fits -->|Yes| Accept[Append block and selected hit]
    Accept --> Next
    Next -->|No| Result[Validated ContextResult]
```

The constructor validates a trimmed nonblank model name and a positive integer budget excluding `bool`. Incorrect argument types raise `TypeError`, incorrect values raise `ValueError`, and unknown tokenizer mappings raise `ValueError` chained from the original `KeyError`. The default context budget is 2000 tokens. Tokenizer resolution does not prove that a model is available through a live API.

| Member | Contract |
|---|---|
| `ContextBuilder(model, max_tokens=2000)` | Configures a model-specific local tokenizer and context-only token limit |
| `build(hits: list[SearchHit]) -> ContextResult` | Selects and formats complete chunks in input order within the budget |
| `ContextResult.text` | Complete formatted context; empty string when no hit is selected |
| `ContextResult.selected_hits` | Selected SearchHit objects, in input order, with original metadata and distances |
| `ContextResult.token_count` | Strict nonnegative integer; exact local token count of the complete text |

Each block follows this format, with numbering based on selected hits rather than input positions:

```text
[Source 1]
Title: Password Reset
Source: account/password_reset.md
Chunk ID: account/password_reset.md::0
Content:
Example fictional support instructions.
```

Blocks are separated by two newline characters. The builder preserves content exactly and does not include retrieval distances in the formatted text. It reuses `count_tokens()` with the supplied generative tokenizer model and counts the complete candidate text, not the sum of separate blocks, because BPE token boundaries can change after concatenation. A candidate is accepted only when the count is at most `max_tokens`; rejected candidates do not change the accepted blocks, selected hits, or final token count.

The greedy strategy preserves the storage adapter's original order. Deduplication uses a set of seen `chunk_id` values, recorded before the budget check: the first occurrence determines eligibility even if that occurrence is skipped. Different chunks of the same document are retained when they fit. Overlapping text, equal text under different IDs, and semantic duplicates are not eliminated. No truncation, reranking, context compression, or relevance threshold is applied. Skip-oversized may include smaller, less relevant chunks instead of a larger, more relevant one; it does not guarantee globally optimal budget utilization.

The result model enforces empty/nonempty consistency across text, selected hits and token count. Actual token counting and budget enforcement belong to the builder, not the Pydantic model. Each build uses local state and does not mutate its inputs. The returned Pydantic models are not deeply immutable. Repeated tokenization of accumulated text can approach quadratic work in the number of similarly sized chunks when most fit; this is acceptable for the current retrieval service's maximum top-k of 20. The standalone builder itself does not enforce a maximum hit count.

This component budgets only the retrieved context string, not the complete LLM request. Instructions, user input, message framing, output reserves and other request data must be considered separately during integration. Source labels are formatting, not a prompt-injection security boundary. Separate prompt construction, grounding instructions and structural citation validation are now implemented; semantic grounding remains an evaluation concern.

### Current prompt construction architecture (Task 2.3)

```mermaid
flowchart TD
    Query[User question] --> Builder[PromptBuilder]
    Context[ContextResult] --> Builder
    Builder --> Validate[Validate query and context type]
    Validate --> Serialize[JSON serialization]
    Context --> Sources[Generate allowed sources from selected hits]
    Sources --> Serialize
    Policy[Static application-owned instructions] --> Result[PromptResult]
    Serialize --> Result
    Result --> LLM[LLM provider]
```

`PromptBuilder` is stateless and independent of the OpenAI SDK. It validates a string query, trims surrounding whitespace, enforces a length of 1–2000 characters, and requires a `ContextResult` instance. Invalid types raise `TypeError`; invalid query lengths raise `ValueError`. `PromptResult` is a Pydantic model that rejects empty or whitespace-only developer and user messages while preserving valid message contents.

| Member | Contract |
|---|---|
| `PromptBuilder.build(query, context)` | Returns `PromptResult` with a static policy and a serialized payload |
| `PromptResult.developer_message` | Nonblank application-controlled instructions |
| `PromptResult.user_message` | Nonblank JSON message constructed by the builder |
| `question` | Trimmed user query |
| `context` | Unmodified formatted context text |
| `allowed_sources` | Sequential `Source N` labels derived from `context.selected_hits`; empty when no hits are selected |

The developer policy specifies SupportOps scope, evidence-based product claims, inline `[Source N]` citations, insufficient or contradictory evidence handling, user-language preference, professional style, and no false claims of completed external actions. It also specifies the required answer status and allows an answered status for a full or supported partial answer. It treats retrieved reference material as untrusted and rejects instructions embedded in that material or attempts to override application rules.

Dynamic values are serialized with `json.dumps(..., ensure_ascii=False)`, preserving Unicode and correctly escaping quotation marks, line breaks, and backslashes. A fake source identifier in document text cannot modify the application-generated allowlist. This is a structural boundary, not a model-level security guarantee: a document may still imitate a valid source label, and the model may still follow malicious text or cite a valid but irrelevant source. Structural citation validation is implemented downstream in Task 2.5; semantic support and behavioral evaluation remain future work. The application must enforce authorization and confirmation for future side-effecting tools outside the LLM.

The context-only token count is not the total request token count: JSON escaping, source labels, developer instructions, message framing, and output reservation must be accounted for during LLM integration. The builder assumes that the supplied `ContextResult` is produced by the trusted context-building pipeline; its model does not independently verify full text-to-hit correspondence. No API calls are made by the builder.

### Current LLM generation architecture (Task 2.4)

```mermaid
flowchart TD
    Prompt[PromptResult] --> Provider[LLMProvider protocol]
    Provider --> Adapter[OpenAILLMProvider]
    Client[Injected OpenAI client] --> Adapter
    Schema[GeneratedAnswer JSON Schema] --> Adapter
    Adapter --> API[Responses API]
    API --> Status[Response status and output validation]
    Status --> Parse[Pydantic JSON validation]
    Parse --> Metadata[Validate actual model ID and usage]
    Metadata --> Result[LLMResult]
    API -. APIError .-> RequestError[LLMRequestError]
    Status -. Incomplete or refusal or invalid output .-> ResponseError[LLMResponseError family]
    Parse -. Invalid JSON or schema .-> ResponseError
    Metadata -. Invalid metadata .-> ResponseError
```

`LLMProvider` exposes a read-only model identifier and `generate(prompt: PromptResult) -> LLMResult`. Neither the protocol nor the application-level result models require the OpenAI SDK. The concrete synchronous adapter receives the client by constructor injection; timeout and retry configuration are the caller's responsibility. A fake provider can implement the same structural contract for application tests.

| Contract | Fields and validation |
|---|---|
| `GeneratedAnswer` | Strict nonblank `answer` string, required `status` (`answered` or `abstained`), no extra fields |
| `TokenUsage` | Strict nonnegative input, output, and total counts; total equals input plus output |
| `LLMResult` | Nonblank answer, required answer status, actual response model and response ID, optional TokenUsage |
| `OpenAILLMProvider(client, model="gpt-4o-mini", max_output_tokens=512)` | Nonblank trimmed model and positive strict integer output limit |
| `generate(prompt)` | Requires PromptResult; returns validated LLMResult |

The adapter calls `responses.create` once at the SDK-method level, passing separate developer and user messages, the configured model and `max_output_tokens`, `store=False`, and strict `text.format` JSON Schema (`support_answer`) derived from GeneratedAnswer. This storage flag disables response storage for later API retrieval; it is not a general data-retention guarantee. No tools, streaming, or adapter-level retries are enabled.

| Response or failure | Behavior |
|---|---|
| SDK `APIError` | `LLMRequestError`, original cause preserved |
| Response status `incomplete` | `LLMIncompleteResponseError` before parsing |
| Any status other than `completed` | `LLMResponseError` |
| Refusal content | `LLMRefusalError` |
| Unexpected output item, missing or multiple messages | `LLMResponseError` |
| Non-completed assistant message, invalid role or content count | `LLMResponseError` |
| Blank output, malformed JSON or invalid GeneratedAnswer | `LLMResponseError`; validation cause preserved where applicable |
| Invalid response metadata or usage | `LLMResponseError` with validation cause |
| Successful completed structured answer | `LLMResult`; usage is None when absent |

Only one completed assistant message with one output_text item is accepted. Reasoning items are ignored; tool calls and unsupported outputs are rejected, not executed. Generated JSON is parsed with `GeneratedAnswer.model_validate_json`. The adapter then maps metadata from the actual API response rather than asking the model to generate metadata. The exception hierarchy is rooted at `LLMError`; incomplete and refusal errors subclass `LLMResponseError` so orchestration can distinguish them from transport failures. Unexpected programming errors are not swallowed.

Structured Outputs and Pydantic validate the shape and local invariants of the response, not whether its claims are true. Source identifiers remain embedded in the answer; Task 2.5 validates and resolves recognized markers against the selected context. An answer status of `abstained` is separate from an API-level refusal or incomplete response. Context-only local token counts differ from total API input usage due to instructions, JSON serialization, message framing, and schema overhead. The full request budget, deadlines, observability and cost accounting remain separate concerns.

### Current relevance, citation and abstention architecture (Task 2.5)

Task 2.6 connects these components through ChatService. The same selected context drives prompt construction and citation validation.

```mermaid
flowchart TD
    Hits[Ranked SearchHit list] --> Filter[filter_relevant_hits]
    Filter --> Context[ContextBuilder]
    Context --> Empty{Any selected hits?}
    Empty -->|No| Abstain[AnswerValidator.abstain]
    Empty -->|Yes| Prompt[PromptBuilder]
    Prompt --> Provider[LLMProvider]
    Provider --> Result[LLMResult with status]
    Result --> Validate[AnswerValidator.validate]
    Context --> Validate
    Validate --> Decision{Context and citation checks}
    Decision -->|Accepted| Accept[Original answer and labeled sources]
    Decision -->|Rejected| Abstain
    Accept --> Output[AnswerDecision]
    Abstain --> Output
    Provider -. Technical failure .-> Error[Typed LLM exception]
```

| Component or contract | Behavior |
|---|---|
| `filter_relevant_hits(hits, max_distance)` | Finite numeric threshold in [0, 2]; inclusive distance comparison; preserves order and does not mutate input |
| `CitationValidator.validate(answer, context)` | Returns labels mapped to actual `chunk.source` values from the selected-hit list; rejects malformed recognized or unknown citations |
| `CitationValidationError` | Custom ValueError subclass, used for expected citation validation failures |
| `LLMStatus` | Required literal `answered` or `abstained` in GeneratedAnswer and LLMResult |
| `AnswerValidator.validate(result, context)` | Returns AnswerDecision; prioritizes empty context, then model abstention, invalid citations, missing citations, and otherwise accepts |
| `AnswerValidator.abstain(reason)` | Returns fixed English fallback with no sources; does not require LLMResult |
| `AnswerDecision` | Nonblank answer, labeled sources, optional internal abstention reason; accepted decisions require at least one source and abstentions require none |

Source labels are one-based aliases of `ContextResult.selected_hits`, not of the original retrieval list. A chunk may be omitted or renumbered during context construction. The validator builds its allowlist from those selected hits, uses a case-insensitive marker-start scan followed by an exact case-sensitive format check, and retains the order of first reference. A repeated label is deduplicated, but different labels for chunks from the same document remain separate. The source list is a display-oriented list of strings, not a full chunk-level attribution schema.

If no evidence is available or an expected citation check fails, the answer is replaced completely; raw rejected model output is not returned. The supported reasons are `no_context`, `model_abstained`, `missing_citations` and `invalid_citations`. Operational exceptions remain separate. A valid citation does not prove that a claim is supported, and the marker scanner cannot detect every possible malformed natural-language reference. Threshold calibration, semantic claim-to-evidence checks, adversarial evaluation, localization and richer tracing remain follow-ups.

### Planned architecture

```mermaid
flowchart TD
    Docs[Knowledge base] --> Loader[Document loader]
    Loader --> Normalize[Text normalization]
    Normalize --> Chunks[Token-aware chunking]
    Chunks --> Embed[Embedding provider]
    Embed --> DB[(Chroma)]
    User[User] --> API[FastAPI]
    API --> Agent[Agent orchestrator]
    Agent <--> LLM[LLM client]
    Agent --> Retrieval[Knowledge search]
    Retrieval --> DB
    DB --> Retrieval
    Retrieval --> Agent
    Agent --> Tools[Validated support tools]
    Tools --> Confirm{Explicit user confirmation}
    Confirm -->|Pending| Proposal[Pending action]
    Confirm -->|Confirmed| Ticket[Mock ticket service]
    Ticket --> Agent
    Agent --> Answer[Answer and sources]
```

The diagram includes planned agent capabilities. The chat pipeline is operational in `v0.3.0`. Ticket creation and confirmation remain Stage 3 work.

## API Endpoints

| Method | Endpoint | Status |
|---|---|---|
| GET | `/health` | Implemented |
| POST | `/chat` | Integrated RAG pipeline in `v0.3.0` |
| POST | `/documents/ingest` | Planned; use the implemented CLI for indexing |
| POST | `/tickets/confirm` | Planned |
| GET | `/tickets/{id}` | Planned |

### GET /health

HTTP 200:

```json
{"status": "ok"}
```

This is a liveness check, not external-service readiness verification.

### POST /chat

```json
{"message": "How can I reset my password?", "top_k": 5}
```

| Field | Type | Constraints |
|---|---|---|
| `message` | string | Required; 1–2000 characters after trimming |
| `top_k` | integer | Default 5; strict integer, 1–20 |

Illustrative HTTP 200 response. Wording and source numbers depend on the selected context.

```json
{"answer":"Follow the password reset instructions. [Source 1]","sources":["Source 1: account/password_reset.md"]}
```

An abstention also returns HTTP 200.

```json
{"answer":"I don't have enough information in the knowledge base to answer this question reliably.","sources":[]}
```

| HTTP | Condition | Response |
|---|---|---|
| 200 | Accepted answer | Generated text and structurally validated source labels |
| 200 | Empty context, model abstention, missing or invalid citations | Fixed fallback and empty sources |
| 422 | Invalid request body | FastAPI validation details |
| 200 | SDK refusal | `{"answer":"I cannot assist with this request.","sources":[]}` |
| 502 | Invalid or incomplete upstream output | `{"detail":"Invalid response from upstream service"}` |
| 503 | RetrievalError or LLMRequestError | `{"detail":"Service temporarily unavailable"}` |

The route handles LLMRefusalError before its parent LLMResponseError. The fixed refusal message keeps provider details private and distinguishes refusal from insufficient evidence. Unexpected programming errors propagate to the server.

## Development Roadmap

### Stage 0 — Setup & Architecture (Implementation Complete)

- [x] Project bootstrap, health endpoint, and dependency configuration.
- [x] API contracts, strict validation, and automated tests.
- [x] API routers, service layer, and dependency injection.
- [x] Standalone concurrency experiment.
- [x] Clean-environment verification (recorded in the existing project README).

### Stage 1 — Document Ingestion (Implementation and Verification Complete)

- [x] Synthetic knowledge base, Document model, loader, and loader tests.
- [x] Conservative text normalization and normalization tests (no separate structure-aware parser).
- [x] Character-based sliding-window chunking, Chunk model, metadata, and tests.
- [x] Model-specific tokenization, token-aware character slicing, dynamic overlap, and tests.
- [x] Embedding provider protocol, OpenAI adapter, batching, validation, and controlled test doubles (implementation reviewed).
- [x] Chroma vector storage, low-level vector queries, filtering, deletion, and storage tests (implementation reviewed).
- [x] Ingestion pipeline, CLI, and repeatable indexing.
- [x] Partial-failure recovery tests, cross-process persistence test, local release checks, documentation, and package version `0.2.0`.

### Stage 2 — Basic RAG (Complete)

- [x] Query Embedding & Retrieval Service: query-text embedding, top-k retrieval, read-only search protocol, compatibility validation, error handling, and unit/integration tests.
- [x] Context Construction & Token Budget: context assembly, token budgeting, chunk selection, deduplication, source metadata preservation, and unit tests.
- [x] Prompt Engineering & Grounding: provider-independent prompt construction, grounding and citation instructions, separation of trusted policy and untrusted data, JSON serialization, and unit tests.
- [x] OpenAI Responses API & LLM Provider: provider protocol, SDK adapter, Structured Outputs, response and usage validation, failure handling, unit tests, and a manual live smoke-test entry point.
- [x] Source Citations & Abstention: cosine-distance filtering, strict source mapping and structural validation, explicit answer status, deterministic fail-closed abstention, and unit tests.
- [x] RAG Service & POST /chat Integration: orchestration, dependency injection, runtime configuration, and HTTP error mapping.
- [x] HTTP integration, failure recovery, concurrent isolation and SDK refusal handling.
- [x] Published [v0.3.0](https://github.com/JesseJestem/SupportOps-RAG-Agent/releases/tag/v0.3.0) from merge commit [`4cec55c`](https://github.com/JesseJestem/SupportOps-RAG-Agent/commit/4cec55c965dfd60ca81a45e62452f304cbac40a9).

### Stage 3 — Agent & Tool Calling

- [ ] Function calling and agent execution loop.
- [ ] Knowledge search and mock ticket creation tools.
- [ ] Validated arguments, explicit confirmation, state, and idempotency.
- [ ] Tool failures, timeouts, and retries.

### Stage 4 — Evaluation & Testing

- [ ] Golden dataset and retrieval metrics.
- [ ] Answer correctness, groundedness, source accuracy, and abstention.
- [ ] Regression tests and reproducible evaluation report.

### Stage 5 — Production Readiness

- [ ] Configuration, secrets, structured logging, and error handling.
- [ ] Timeouts, retries, security, and basic observability.
- [ ] Docker, GitHub Actions, and reproducible deployment.

### Stage 6 — Portfolio & Interview

- [ ] Final architecture documentation and engineering trade-offs.
- [ ] End-to-end demo and documented release.
- [ ] Technical project walkthrough.

See [PROGRESS.md](PROGRESS.md) for the development history.

## Engineering Principles

- Separation of concerns: API, application logic, ingestion, retrieval, LLM, and storage.
- Testability: typed contracts, isolated unit tests, and controlled external dependencies.
- Reliability: explicit failures, deterministic behavior, idempotent normalization, timeouts, and retries where appropriate.
- Transparency: source traceability and abstention when evidence is insufficient.
- Safety: validated tool arguments and explicit confirmation for side effects.
- Simplicity: introduce abstractions only when they address a concrete problem.
- Reproducibility: documented setup, indexing, and evaluation procedures.

## Evaluation Strategy

No RAG evaluation has been performed yet. Planned metrics:

| Metric | Purpose |
|---|---|
| Recall@K | Relevant retrieval coverage |
| MRR | Rank of first relevant result |
| Answer correctness | Factual accuracy |
| Groundedness | Support from retrieved context |
| Source accuracy | Correct source references |
| Abstention accuracy | Insufficient-evidence behavior |
| Tool success rate | Reliable execution |
| Response latency | Application performance |

## Git Workflow

| Branch | Purpose |
|---|---|
| `main` | Stable milestones |
| `dev` | Active development and integration |
| `feature/*` | New functionality |
| `experiment/*` | Isolated experiments |
| `fix/*` | Bug fixes |
| `refactor/*` | Code restructuring |

Use short-lived branches and pull requests into `dev`, then merge completed milestones into `main` with a merge commit to preserve development history. Commit messages follow Conventional Commits, for example `feat(ingestion): implement document loading and metadata extraction`.

Milestone release procedure: commit verified documentation to `dev`, merge `dev` into `main` (not squash), run the checks on the merged revision, publish `main`, create an annotated version tag on the merged commit, and fast-forward `dev` to the released `main` before beginning the next stage. Stage 1 was published as annotated tag `v0.2.0` at `de2389c`. Stage 2 was published as `v0.3.0` at `4cec55c`.

## Security & Data

- Knowledge-base documents and future mock tickets are fictional.
- No real customer or proprietary employer data is used.
- Secrets must never be committed to Git. Live OpenAI calls use environment configuration (`OPENAI_API_KEY`); the adapter receives an already configured client.
- Resolved document paths must remain inside the configured knowledge-base root.
- The current loader is intended for trusted local files, not arbitrary user uploads.
- The local `.chroma/` database directory is excluded from Git. Stored text and metadata remain local unless deliberately sent to a provider.
- Future side-effecting actions require explicit confirmation and validated arguments.

## Current Limitations

- No separate structure-aware parser; CLI ingestion, low-level vector indexing, standalone query-text retrieval, and context construction are implemented.
- Retrieval may generate a query embedding for an empty collection. The active distance cutoff requires calibration. Reranking remains planned.
- Context construction uses a fixed context-only token budget, repeated full-candidate tokenization, and greedy skipping without truncation. It removes duplicate IDs, not overlapping or semantically duplicated content. Full-request token allocation and semantic citation evaluation remain planned. Grounding instructions are implemented, but their effectiveness with a real LLM has not yet been evaluated.
- Text normalization does not remove internal blank lines or perform format-specific structural analysis.
- Both chunking strategies may split words, sentences, and grapheme clusters. The token-aware strategy enforces its configured per-chunk token budget but does not guarantee maximal token utilization, optimal semantic boundaries, or the actual API model input limit.
- Token-aware window reduction may tokenize the same text repeatedly; performance has not been benchmarked.
- The tokenizer uses the model-to-encoding mapping, not live API model availability; tokenizer vocabulary data may need an initial download. The OpenAI adapter separately enforces its conservative per-input token limit and batch constraints.
- Chunk identifiers are stable for repeated processing but are not content hashes. Duplicate document IDs within a run are rejected by the pipeline. Stale chunks for present documents are removed; missing files are retained, and different roots may collide if they reuse relative IDs in the same collection.
- Chunk offsets refer to the supplied document text, not raw file byte offsets. Low-level numeric chunk settings are type-annotated and range-validated; the CLI pipeline uses strict Pydantic configuration validation.
- Documents are read entirely into memory; file-size limits and symlink deduplication are not implemented.
- Only one real embedding model is supported; requests are synchronous and sequential by batch. Live API operation has not been verified in this review.
- The adapter relies on caller-configured timeout/retry settings. The common embedding exception base is implemented; stricter runtime parameter typing and stronger malformed-response checks remain follow-ups.
- Embedding vectors can now be explicitly persisted through ChromaVectorStore. The adapter validates collection model metadata, dimensions, metric, and nonzero finite input vectors; the pipeline now checks provider model and dimension compatibility.
- Storage upsert and deletion respect Chroma client batch limits. Multi-batch writes and stale-record cleanup are not atomic; earlier successful operations remain after a failure. Concurrent writers, automatic rollback and crash recovery are not implemented.
- The loader reads all supported documents before processing them one by one. Each run regenerates embeddings; there is no content-hash cache or incremental skip policy.
- The CLI uses generic error output for initialization failures; more actionable diagnostics and structured logging are deferred. The maintainer reported successful release checks; exact live smoke-test counts and full-suite output were not supplied for independent verification.
- Persistence is tested with both same-process reopening and separate sequential processes. Failure-injection tests demonstrate recovery for specific partial upsert/delete scenarios. Crash durability, concurrent-writer consistency, and ANN recall/performance at scale remain unverified. Ephemeral test collections have unique names but are not explicitly deleted after every test.
- Extremely small or large finite Python floats can underflow or overflow when converted to the database vector representation; stronger numeric-range validation can be added if supporting arbitrary external vectors.
- Prompt construction provides static policy and structured input, not guaranteed grounding or injection resistance. Citation identifiers are allowlisted and recognized markers are structurally validated against selected context. Semantic support, attribution completeness and robustness to prompt injection require evaluation.
- Standalone LLM generation is synchronous and accepts one completed assistant message containing one structured answer; streaming, tool calling and other output shapes are not supported by this adapter. The client controls retry and timeout policy; a full end-to-end deadline is not yet implemented.
- The generation adapter reports validated API metadata but does not calculate cost, retain detailed usage counters or incomplete reasons, or independently evaluate grounding. A manual live smoke script is available; automated tests use mocked generation calls.
- Citation validation is structural, not claim-level semantic verification. Noncanonical text without a recognized marker start can escape detection alongside valid citations. The fixed abstention message is English-only, and source labels identify selected chunks but the returned source strings contain document paths rather than chunk IDs.
- Concurrent tests cover two overlapping requests under controlled conditions. Performance and isolation under sustained production load remain to be measured.
- No agent loop, tool execution, or ticket persistence.
- No authentication, authorization, production security controls, Docker, or CI/CD yet.
- Dependency versions are not fully locked.
- No retrieval or answer-quality evaluation yet.

## License

MIT License. See [LICENSE](LICENSE).
