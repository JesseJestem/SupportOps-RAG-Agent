# SupportOps RAG Agent

**AI-powered support assistant with RAG, tool calling, and FastAPI**

SupportOps RAG Agent is a Python portfolio project exploring how retrieval-augmented generation (RAG) and LLM tool calling can support SaaS customer service workflows. The goal is a reliable, testable assistant that answers questions using a knowledge base, cites its sources, and creates mock support tickets only after explicit user confirmation.

> **Status:** Stage 1 in progress — document preparation and the OpenAI embedding provider implemented on `dev`.
> **Next milestone:** Persistent Chroma vector storage.

## Overview

The planned assistant will retrieve relevant support documentation, generate grounded answers with sources, execute validated tools, require confirmation for ticket creation, and measure retrieval and answer quality through reproducible evaluation. All knowledge-base content is fictional. The project deliberately avoids LangChain and LangGraph to make the underlying mechanisms explicit.

## Current Features

- Installable Python package using a `src` layout and `pyproject.toml`.
- FastAPI application with `GET /health` and a typed `POST /chat` stub.
- Pydantic v2 request/response validation, whitespace normalization, and strict retrieval parameter constraints.
- Separate API routers and service layer, with request-scoped dependency injection and test overrides.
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
- 148 defined automated test cases (28 Stage 0, 20 loading, 14 normalization, 29 character-based chunking, 5 tokenizer, 23 token-aware chunking, 3 provider contract, and 26 OpenAI adapter cases).
- Standalone FastAPI concurrency experiment and HTTP benchmark.
- Ruff and mypy development tooling.

The chat endpoint still returns a fixed response. Document preparation and embedding generation are independently callable components, not yet connected through an automated ingestion pipeline or the HTTP API. Vector indexing, retrieval, and generative LLM integration are planned.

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
| Vector database | Chroma | Planned |
| LLM | OpenAI Responses API | Planned |
| Containerization | Docker | Planned |
| CI/CD | GitHub Actions | Planned |

## Getting Started

### Prerequisites

- Python 3.12 or higher; development uses Python 3.13 on Windows.
- Git and pip.

No API key or external database is required to run the current HTTP application or automated tests. Live embedding generation requires a valid `OPENAI_API_KEY` and network access; the first use of an uncached tokenizer vocabulary may also require network access.

### Installation

```bash
git clone https://github.com/JesseJestem/SupportOps-RAG-Agent.git
cd SupportOps-RAG-Agent
git switch dev
python -m venv .venv
```

Use `dev` for the current development implementation; `main` contains stable milestones.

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
```

The suite defines 148 test cases: 28 API, schema, service, and dependency-injection cases from Stage 0, 20 document-loading cases, 14 normalization cases, 29 character-based chunking cases, 5 tokenizer cases, 23 token-aware chunking cases, 3 provider contract cases, and 26 OpenAI adapter cases. Loader tests use `tmp_path` and cover metadata, UTF-8, supported formats, invalid input, recursive traversal, deterministic ordering, stable identifiers, path containment, and fail-fast behavior. Normalization tests cover line endings, NFC, compatibility characters, whitespace and Markdown preservation, invalid input, idempotency, metadata preservation, and non-mutation. Normalization and chunking tests run without filesystem or network access. Chunking tests cover sliding windows, overlaps, final boundaries, parameter validation, offsets, nonblank content, metadata, stable identifiers, Unicode, immutability, multiple documents, and model invariants. Tokenizer and token-aware chunking tests exercise model mappings, empty and Unicode text, special-token-like text, token and character limits, shrinking windows, offsets, coverage, dynamic overlap, errors, stable identifiers, non-mutation, and batch behavior. They use real tiktoken encodings, which may require a first-use vocabulary download. Embedding tests use a deterministic fake and mocked OpenAI client with SDK response objects. They exercise input validation, batching, index ordering, vector dimensions, non-finite values, and error translation without making paid API calls. Run the commands to verify the current checkout; defined case counts do not imply a successful test run.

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
│   └── benchmark.py
├── src/supportops/
│   ├── __init__.py
│   ├── main.py
│   ├── schemas.py
│   ├── api/
│   │   ├── __init__.py
│   │   ├── chat.py
│   │   ├── dependencies.py
│   │   └── health.py
│   ├── services/
│   │   ├── __init__.py
│   │   └── chat.py
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── chunker.py
│   │   ├── loader.py
│   │   ├── models.py
│   │   ├── normalizer.py
│   │   └── tokenizer.py
│   └── embeddings/
│       ├── __init__.py
│       ├── exceptions.py
│       ├── openai_provider.py
│       └── provider.py
├── tests/
│   ├── conftest.py
│   ├── test_chat.py
│   ├── test_chat_service.py
│   ├── test_chunker.py
│   ├── test_document_loader.py
│   ├── test_embedding_provider.py
│   ├── test_health.py
│   ├── test_normalizer.py
│   ├── test_openai_embedding_provider.py
│   ├── test_token_aware_chunker.py
│   └── test_tokenizer.py
├── .gitignore
├── LICENSE
├── PROGRESS.md
├── README.md
└── pyproject.toml
```

The API layer handles HTTP contracts and routing. The service layer contains application logic. The ingestion package is independent of FastAPI and external AI services. The embeddings package defines a provider contract, an OpenAI adapter, and application-level exceptions. Experiments are isolated from the application.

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
    Handler --> Service[ChatService - fixed response]
    Service --> Response[ChatResponse]
```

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

The loader, normalizer, tokenizer, and both chunking strategies are independently callable. This diagram shows manual composition, not an implemented pipeline or HTTP endpoint.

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
    Caller[Caller or future ingestion pipeline] --> Port[EmbeddingProvider protocol]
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
