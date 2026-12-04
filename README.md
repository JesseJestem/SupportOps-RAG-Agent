# SupportOps RAG Agent

**AI-powered support assistant with RAG, tool calling, and FastAPI**

SupportOps RAG Agent is a Python portfolio project exploring how retrieval-augmented generation (RAG) and LLM tool calling can support SaaS customer service workflows. The goal is a reliable, testable assistant that answers questions using a knowledge base, cites its sources, and creates mock support tickets only after explicit user confirmation.

> **Status:** Stage 1 in progress — document loading and text normalization implemented on `dev`.
> **Next milestone:** Text chunking and chunk metadata.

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
- 62 defined automated test cases (28 Stage 0, 20 document-loading, and 14 normalization cases).
- Standalone FastAPI concurrency experiment and HTTP benchmark.
- Ruff and mypy development tooling.

The chat endpoint still returns a fixed response. Document loading and normalization are independent components and are not yet connected to the API or an automated ingestion pipeline. Embeddings, vector indexing, retrieval, and LLM integration are planned.

## Tech Stack

| Category | Technologies | Status |
|---|---|---|
| Language | Python 3.12+ | Implemented |
| Backend | FastAPI, Uvicorn | Implemented |
| Validation | Pydantic v2 | Implemented |
| Document loading | pathlib, UTF-8 Markdown/TXT | Implemented |
| Text normalization | unicodedata, Unicode NFC | Implemented |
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

### Loading and Normalizing the Knowledge Base

From the repository root, with the environment activated:

```python
from pathlib import Path
from supportops.ingestion.loader import load_documents
from supportops.ingestion.normalizer import normalize_document

documents = load_documents(Path("data/knowledge_base"))
normalized_documents = [normalize_document(document) for document in documents]

for document in normalized_documents:
    print(document.document_id, document.category, document.file_type)
```

Run this example in a Python session. The current sample knowledge base contains six documents. This example explicitly composes the loader and normalizer in memory. The loader does not normalize documents automatically. Normalization returns new Document instances; the original objects remain unchanged. This workflow does not create chunks, generate embeddings, or index a vector database.

### Running Tests

```bash
python -m pytest -v
python -m pytest tests/test_document_loader.py -v
python -m pytest tests/test_normalizer.py -v
```

The suite defines 62 test cases: 28 API, schema, service, and dependency-injection cases from Stage 0, 20 document-loading cases, and 14 normalization cases. Loader tests use `tmp_path` and cover metadata, UTF-8, supported formats, invalid input, recursive traversal, deterministic ordering, stable identifiers, path containment, and fail-fast behavior. Normalization tests cover line endings, NFC, compatibility characters, whitespace and Markdown preservation, invalid input, idempotency, metadata preservation, and non-mutation. They run without filesystem or network access. Run the commands to verify the current checkout.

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
│       ├── loader.py
│       ├── models.py
│       └── normalizer.py
├── tests/
│   ├── conftest.py
│   ├── test_chat.py
│   ├── test_chat_service.py
│   ├── test_document_loader.py
│   ├── test_health.py
│   └── test_normalizer.py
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
```

The loader and normalizer are independently callable. This diagram shows manual composition, not an implemented pipeline or HTTP endpoint.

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
- [ ] 1.3 — Text chunking and chunk metadata.
- [ ] 1.4 — Tokenization and token-aware chunking.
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

- No separate structure-aware parser, automated ingestion pipeline, chunking, embeddings, vector indexing, or retrieval yet.
- Text normalization does not remove internal blank lines or perform format-specific structural analysis. Repeated removal from the front of a list can be quadratic for inputs with many leading blank lines; the current implementation targets small local documents.
- Documents are read entirely into memory; file-size limits and symlink deduplication are not implemented.
- Chat returns a fixed response; ingestion is not connected to HTTP.
- No agent loop, tool execution, or ticket persistence.
- No authentication, authorization, production security controls, Docker, or CI/CD yet.
- Dependency versions are not fully locked.
- No retrieval or answer-quality evaluation yet.

## License

MIT License. See [LICENSE](LICENSE).