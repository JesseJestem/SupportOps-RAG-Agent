# Development Progress

> Current milestone: Stage 1 — Document Ingestion. Task 1.1 implemented; final verification pending. Next: Task 1.2 — Parsing & Text Normalization.

This log tracks implementation milestones, engineering decisions, and remaining project work.

## Stage 0 — Setup & Architecture

### 2026-11-24 to 2026-11-26 — Project Bootstrap

- Initialized the Git repository and installable Python package using a `src` layout and `pyproject.toml`.
- Configured runtime and development dependencies, virtual environments, pytest, Ruff, and mypy.
- Implemented the FastAPI application and `GET /health`.
- Added the initial API test, README, MIT license, and `.gitignore`.
- Adopted `httpx2` for TestClient integration tests.

### 2026-11-26 — API Testing

- Added a reusable TestClient fixture with setup and teardown.
- Added parametrized endpoint tests, HTTP status checks, and response assertions.
- Expanded test coverage to eight cases.
- Merged PR #2 into `dev`.

### 2026-11-27 — Chat API Contract & Validation

- Added Pydantic v2 request and response models.
- Implemented `POST /chat` with a placeholder response.
- Added whitespace normalization, message length constraints, and strict `top_k` validation.
- Added positive, negative, and boundary tests, bringing the suite to 26 cases.
- Merged PR #3 into `dev`.

### 2026-11-27 — API & Service Layer Refactoring

- Extracted health and chat routers using `APIRouter`.
- Introduced `ChatService` and separated HTTP handling from application logic.
- Added an isolated service unit test while preserving existing API contracts.
- Expanded the test suite to 27 cases.
- Merged PR #4 into `dev`.

### 2026-11-28 — Dependency Injection

- Introduced `get_chat_service` and FastAPI `Depends`.
- Separated dependency construction from endpoint logic.
- Added a stub service and dependency override integration test with cleanup.
- Expanded the test suite to 28 cases.

### 2026-11-30 — Asynchronous Execution Experiment

- Added an isolated FastAPI application comparing synchronous, blocking asynchronous, non-blocking asynchronous, and thread-offloaded endpoints.
- Implemented a benchmark using a shared asynchronous HTTP client, `asyncio.gather`, request timeouts, and `perf_counter` timing.
- Sent five concurrent requests to each endpoint, checking successful HTTP responses.
- Merged PR #5 into `dev` without changing the main API contracts.

### 2026-12-01 — Stage 0 Milestone

- Completed the installable package, modular API, typed contracts, dependency injection, and 28 automated test cases.
- Added linting, formatting, static type checking, and concurrency experiment documentation.
- Integrated Stage 0 into `main`.
- Clean-environment verification is marked complete in the existing README; the `v0.1.0` release tag should be confirmed separately.

## Stage 1 — Document Ingestion

### 2026-12-02 — Task 1.1: Knowledge Base & Document Loader

**Completed implementation**

- Created six fictional Markdown and TXT support documents covering account security, billing, subscription limits, login troubleshooting, and API errors.
- Added an independent `supportops.ingestion` package.
- Implemented a typed Pydantic `Document` model with metadata and nonblank content validation.
- Implemented `load_document()` and `load_documents()` with explicit UTF-8 decoding, recursive traversal, supported-format filtering, and deterministic sorting.
- Used knowledge-base-relative POSIX paths for stable document identifiers and source references.
- Derived titles from filenames and categories from the first relative directory, with a `general` fallback.
- Added resolved-path containment validation and fail-fast behavior for invalid supported documents.
- Added 20 parametrized and standalone document-loading test cases using `pytest` and `tmp_path`, bringing the defined suite to 48 cases.
- Integrated the implementation into `dev` without adding new runtime dependencies or changing API contracts.

**Engineering decisions**

- Keep filesystem loading independent of FastAPI and external AI providers.
- Preserve decoded content and Markdown structure for subsequent parsing and normalization.
- Use synchronous file I/O for the initial offline ingestion workflow.
- Reject invalid supported documents instead of silently indexing incomplete data.
- Skip unsupported formats during recursive discovery.

**Verification**

- [x] Source-code review of document model, loader, tests, and synthetic documents.
- [x] Confirm current-checkout `pip check`, Ruff, mypy, and pytest results.

**Known limitations**

- The loader reads complete files into memory and is designed for trusted local documents.
- Symlink deduplication and stronger model-level source invariants are deferred.
- Parsing, normalization, chunking, embeddings, vector storage, and retrieval are not implemented yet.

**Next task:** Task 1.2 — Parsing & Text Normalization.

### Stage 1 Checklist

- [x] 1.1 — Knowledge base, Document model, loader, and loader tests implemented.
- [ ] 1.2 — Parsing and text normalization.
- [ ] 1.3 — Text chunking and metadata propagation.
- [ ] 1.4 — Tokenization and token-aware chunking.
- [ ] 1.5 — Embedding provider and test doubles.
- [ ] 1.6 — Chroma vector storage.
- [ ] 1.7 — Ingestion pipeline and CLI.
- [ ] 1.8 — Integration tests, documentation, and release verification.

## Roadmap

| Stage | Milestone | Status |
|---|---|---|
| 0 | Setup & Architecture | Implementation complete |
| 1 | Document Ingestion | In progress |
| 2 | Basic RAG | Planned |
| 3 | Agent & Tool Calling | Planned |
| 4 | Evaluation & Testing | Planned |
| 5 | Production Readiness | Planned |
| 6 | Portfolio & Interview | Planned |
