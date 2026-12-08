# SupportOps RAG Agent

**AI-powered support assistant with RAG, tool calling, and FastAPI**

SupportOps RAG Agent is a Python portfolio project exploring how retrieval-augmented generation (RAG) and LLM tool calling can support SaaS customer service workflows. The goal is a reliable, testable assistant that answers questions using a knowledge base, cites its sources, and creates mock support tickets only after explicit user confirmation.

> **Status:** Stage 1 in progress — document loading, text normalization, character-based and token-aware chunking implemented on `dev`.
> **Next milestone:** Embedding provider.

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
- 119 defined automated test cases (28 Stage 0, 20 loading, 14 normalization, 29 character-based chunking, 5 tokenizer, and 23 token-aware chunking cases).
- Standalone FastAPI concurrency experiment and HTTP benchmark.
- Ruff and mypy development tooling.

The chat endpoint still returns a fixed response. Document loading, normalization, and chunking are independent components and are not yet connected to the API or an automated ingestion pipeline. Embeddings, vector indexing, retrieval, and LLM integration are planned.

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
| Embeddings | OpenAI Embeddings API | Planned |
| Vector database | Chroma | Planned |
| LLM | OpenAI Responses API | Planned |
| Containerization | Docker | Planned |
| CI/CD | GitHub Actions | Planned |

## Getting Started

### Prerequisites

- Python 3.12 or higher; development uses Python 3.13 on Windows.
- Git and pip.

No API key or external database is required for the current implementation.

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

### Running Tests

```bash
python -m pytest -v
python -m pytest tests/test_document_loader.py -v
python -m pytest tests/test_normalizer.py -v
python -m pytest tests/test_chunker.py -v
python -m pytest tests/test_tokenizer.py -v
python -m pytest tests/test_token_aware_chunker.py -v
```

The suite defines 119 test cases: 28 API, schema, service, and dependency-injection cases from Stage 0, 20 document-loading cases, 14 normalization cases, 29 character-based chunking cases, 5 tokenizer cases, and 23 token-aware chunking cases. Loader tests use `tmp_path` and cover metadata, UTF-8, supported formats, invalid input, recursive traversal, deterministic ordering, stable identifiers, path containment, and fail-fast behavior. Normalization tests cover line endings, NFC, compatibility characters, whitespace and Markdown preservation, invalid input, idempotency, metadata preservation, and non-mutation. Normalization and chunking tests run without filesystem or network access. Chunking tests cover sliding windows, overlaps, final boundaries, parameter validation, offsets, nonblank content, metadata, stable identifiers, Unicode, immutability, multiple documents, and model invariants. Tokenizer and token-aware chunking tests exercise model mappings, empty and Unicode text, special-token-like text, token and character limits, shrinking windows, offsets, coverage, dynamic overlap, errors, stable identifiers, non-mutation, and batch behavior. They use real tiktoken encodings, which may require a first-use vocabulary download. Run the commands to verify the current checkout; defined case counts do not imply a successful test run.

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
│   └── ingestion/
│       ├── __init__.py
│       ├── chunker.py
│       ├── loader.py
│       ├── models.py
│       ├── normalizer.py
│       └── tokenizer.py
├── tests/
│   ├── conftest.py
│   ├── test_chat.py
│   ├── test_chat_service.py
│   ├── test_chunker.py
│   ├── test_document_loader.py
│   ├── test_health.py
│   ├── test_normalizer.py
│   ├── test_token_aware_chunker.py
│   └── test_tokenizer.py
├── .gitignore
├── LICENSE
├── PROGRESS.md
├── README.md
└── pyproject.toml
```

The API layer handles HTTP contracts and routing. The service layer contains application logic. The ingestion package is independent of FastAPI and external AI services. Experiments are isolated from the application.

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

`max_tokens` must be positive; `chunk_size` and `chunk_overlap` retain the baseline range constraints. These internal settings are type-annotated, not strictly runtime type-validated. The budget is a configured local text-token limit, not a check against the embedding API's model-specific maximum or total batch limits. Those checks belong at the embedding-provider boundary.

Each shrink loop performs at most logarithmically many reductions in the initial character-window size. Repeated encoding can increase CPU work, especially with short accepted windows or large documents; actual throughput should be measured before further optimization. No embedding API calls occur during tokenization or chunking.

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

This diagram is a target architecture. Ticket confirmation will be enforced in application logic, not delegated to the LLM. The initial ingestion entry point is planned as a CLI independent of HTTP.

## API Endpoints

| Method | Endpoint | Status |
|---|---|---|
| GET | `/health` | Implemented |
| POST | `/chat` | Implemented (stub) |
| POST | `/documents/ingest` | Planned; CLI first |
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

Current HTTP 200 response:

```json
{"answer": "Chat is not implemented yet.", "sources": []}
```

Invalid request data returns HTTP 422. The message length constraint counts characters, not tokens. The endpoint does not yet perform retrieval or call an LLM.

## Development Roadmap

### Stage 0 — Setup & Architecture (Implementation Complete)

- [x] Project bootstrap, health endpoint, and dependency configuration.
- [x] API contracts, strict validation, and automated tests.
- [x] API routers, service layer, and dependency injection.
- [x] Standalone concurrency experiment.
- [x] Clean-environment verification (recorded in the existing project README).

### Stage 1 — Document Ingestion (In Progress)

- [x] 1.1 — Synthetic knowledge base, Document model, loader, and loader tests.
- [x] 1.2 — Conservative text normalization and normalization tests (no separate structure-aware parser).
- [x] 1.3 — Character-based sliding-window chunking, Chunk model, metadata, and tests.
- [x] 1.4 — Model-specific tokenization, token-aware character slicing, dynamic overlap, and tests.
- [ ] 1.5 — Embedding provider with controlled test doubles.
- [ ] 1.6 — Persistent Chroma vector storage.
- [ ] 1.7 — Ingestion pipeline, CLI, and repeatable indexing.
- [ ] 1.8 — Integration tests, documentation, and release verification.

### Stage 2 — Basic RAG

- [ ] Vector similarity search and top-k retrieval.
- [ ] Context construction and OpenAI Responses API integration.
- [ ] Grounded answers, source references, and insufficient-context handling.
- [ ] Retrieval and RAG integration tests.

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

Use short-lived branches and pull requests into `dev`, then merge completed milestones into `main`. Commit messages follow Conventional Commits, for example `feat(ingestion): implement document loading and metadata extraction`.

## Security & Data

- Knowledge-base documents and future mock tickets are fictional.
- No real customer or proprietary employer data is used.
- Secrets must never be committed to Git; future credentials will use environment configuration.
- Resolved document paths must remain inside the configured knowledge-base root.
- The current loader is intended for trusted local files, not arbitrary user uploads.
- Future side-effecting actions require explicit confirmation and validated arguments.

## Current Limitations

- No separate structure-aware parser, automated ingestion pipeline, embeddings, vector indexing, or retrieval yet.
- Text normalization does not remove internal blank lines or perform format-specific structural analysis.
- Both chunking strategies may split words, sentences, and grapheme clusters. The token-aware strategy enforces its configured per-chunk token budget but does not guarantee maximal token utilization, optimal semantic boundaries, or the actual API model input limit.
- Token-aware window reduction may tokenize the same text repeatedly; performance has not been benchmarked.
- The tokenizer uses the model-to-encoding mapping, not live API model availability; tokenizer vocabulary data may need an initial download. The embedding provider must separately validate model limits and batch constraints.
- Chunk identifiers are stable for repeated processing but are not content hashes. Duplicate document identifiers can cause collisions; stale chunk removal on re-indexing is not implemented.
- Chunk offsets refer to the supplied document text, not raw file byte offsets. Numeric chunk settings are type-annotated and range-validated but not strictly runtime type-validated.
- Documents are read entirely into memory; file-size limits and symlink deduplication are not implemented.
- Chat returns a fixed response; ingestion is not connected to HTTP.
- No agent loop, tool execution, or ticket persistence.
- No authentication, authorization, production security controls, Docker, or CI/CD yet.
- Dependency versions are not fully locked.
- No retrieval or answer-quality evaluation yet.

## License

MIT License. See [LICENSE](LICENSE).
