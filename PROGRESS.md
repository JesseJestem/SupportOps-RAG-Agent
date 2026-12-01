# Development Progress

> Current milestone: Stage 0 implementation complete. Stage 1 is next.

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

**Implemented**

- Installable Python package and modular FastAPI application.
- Typed API contracts, input validation, and response serialization.
- API and service layer separation with dependency injection.
- Unit and API integration test suite containing 28 cases.
- Automated linting, formatting, and static type checking configuration.
- Reproducible concurrency experiment and benchmark instructions.
- Updated project documentation and roadmap.

**Verification before release**

- [ ] Install the project and development dependencies in a fresh virtual environment.
- [ ] Run `pip check`, Ruff, mypy, and pytest.
- [ ] Verify application startup and the `/health` and `/chat` endpoints.
- [ ] Merge `dev` into `main` and tag the Stage 0 milestone as `v0.1.0`.

**Current limitations**

- Chat responses are placeholders; no retrieval or LLM integration is implemented.
- Document ingestion, embeddings, vector storage, and tool calling are planned for subsequent stages.
- Docker, CI/CD, and production security controls are not implemented yet.

## Stage 1 — Document Ingestion (Next)

- [ ] Create a fictional SaaS support knowledge base in Markdown and TXT.
- [ ] Implement document loading, normalization, and metadata extraction.
- [ ] Implement chunking and token-aware text processing.
- [ ] Integrate an embedding provider and Chroma vector storage.
- [ ] Add unit and integration tests for the ingestion pipeline.
- [ ] Document setup, indexing procedures, and design decisions.

## Roadmap

| Stage | Milestone | Status |
|---|---|---|
| 0 | Setup & Architecture | Implementation complete |
| 1 | Document Ingestion | Next |
| 2 | Basic RAG | Planned |
| 3 | Agent & Tool Calling | Planned |
| 4 | Evaluation & Testing | Planned |
| 5 | Production Readiness | Planned |
| 6 | Documentation & Project Release | Planned |
