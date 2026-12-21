# Development Progress

> Stage 2 — Basic RAG complete. Stable release [v0.3.0](https://github.com/JesseJestem/SupportOps-RAG-Agent/releases/tag/v0.3.0). Next milestone: Stage 3 — Agent & Tool Calling.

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
- Added whitespace normalization, message length constraints, and strict `top_k` validation.ф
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
- [x] Confirm current-checkout `pip check`, Ruff, mypy, and pytest results (recorded in the repository progress log).

**Known limitations**

- The loader reads complete files into memory and is designed for trusted local documents.
- Symlink deduplication and stronger model-level source invariants are deferred.
- At this milestone, parsing, normalization, chunking, embeddings, vector storage, and retrieval were not implemented yet.

### 2026-12-04 — Task 1.2: Parsing & Text Normalization

**Completed implementation**

- Added `supportops.ingestion.normalizer` with typed `normalize_text()` and `normalize_document()` functions.
- Converted CRLF and CR line endings to LF and applied Unicode NFC normalization using the standard library.
- Removed leading and trailing blank lines while preserving internal blank lines, indentation, tabs, significant trailing spaces, and Markdown formatting.
- Rejected empty and whitespace-only text with `ValueError`.
- Preserved all Document metadata and created new validated instances using `model_dump()` and `Document.model_validate()` without mutating the original document.
- Added 14 automated normalization test cases, bringing the defined suite to 62 cases.
- Integrated the changes into `dev` (commit `016440f`) without modifying the loader, API contracts, or runtime dependencies.

**Engineering decisions**

- Use conservative NFC normalization instead of NFKC to avoid changing compatibility characters.
- Keep text normalization deterministic, idempotent, and free from filesystem and network side effects.
- Keep the loader and normalizer independent until the ingestion pipeline is implemented.
- Preserve Markdown structure for later chunking rather than introduce a dedicated parser prematurely.
- Revalidate normalized documents instead of using unvalidated Pydantic model updates.

**Verification**

- [x] Source-code review of the normalizer, Document model, and tests.
- [x] All 14 normalization cases passed in an isolated reproduction of the reviewed source and tests using Python 3.13.5, Pydantic 2.13.5, and pytest 9.0.2.
- [x] Confirm full-checkout `pip check`, Ruff, mypy, and all 62 pytest cases in the project environment.

**Known limitations**

- At this milestone, repeated `list.pop(0)` could introduce quadratic complexity for documents with many leading blank lines. This was addressed in Task 1.3.
- A separate structure-aware parser is not implemented. The normalizer intentionally preserves document structure rather than extracting an abstract syntax tree.
- At this milestone, the loader and normalizer were not connected through an automated ingestion pipeline. Chunking, tokenization, embeddings, vector storage, and retrieval were still planned.

**Next task at this milestone:** Task 1.3 — Text Chunking.

### 2026-12-05 — Task 1.3: Text Chunking

**Completed implementation**

- Added `Chunk`, a typed Pydantic model containing parent document metadata, nonblank content, stable identifiers, sequential indices, and character offsets.
- Added strict nonnegative integer constraints and cross-field validation for ordered offsets and content length.
- Implemented `chunk_document()` and `chunk_documents()` in `supportops.ingestion.chunker` using character-based sliding windows (defaults: 500 characters and 100 characters of overlap).
- Added shared range validation, including validation for an empty document batch.
- Preserved original text slices and all document metadata; skipped whitespace-only windows and stopped when reaching the end of the input text.
- Generated deterministic chunk IDs in the form `<document_id>::<chunk_index>` and preserved document and chunk order without mutating inputs.
- Optimized normalizer boundary trimming using indices and slicing, replacing repeated front-of-list removals.
- Added 29 automated chunking test cases, bringing the defined suite to 91 cases.
- Integrated changes into `dev` (commit `bd13b88`) without introducing runtime dependencies or changing HTTP contracts.

**Engineering decisions**

- Use character-based sliding-window chunking as a simple evaluation baseline before token-aware and structure-aware alternatives.
- Keep the loader, normalizer, and chunker independently callable until the pipeline is introduced.
- Preserve exact input-text offsets and metadata for source traceability; offsets are not raw file byte positions.
- Use deterministic position-based IDs for repeatable indexing, with duplicate-document handling and stale-record cleanup deferred to ingestion orchestration.
- Avoid quadratic list-shifting work in text normalization.

**Verification**

- [x] Static source review of the chunker, Chunk model, optimized normalizer, and 29 new test cases.
- [x] Previously recorded independent isolated checks on a manually reproduced implementation: 117,792 small-input chunking configurations passed, including coverage of non-whitespace characters, size bounds, metadata, stable IDs, offsets, and non-mutation. Additional invalid-parameter and normalization checks passed. Environment: Python 3.13.5 and Pydantic 2.13.5.
- [x] Run the actual repository test suite (91 defined cases), Ruff, mypy, and `pip check` in the project environment. The isolated checks are not a substitute for the repository test suite.

**Known limitations**

- Character-based splitting does not enforce token limits and may split words, sentences, or grapheme clusters.
- Large overlap increases repeated text processing and output memory.
- Chunk settings have type hints and numeric range checks but no strict runtime type validation.
- Duplicate document IDs and stale chunks after updates require explicit handling during indexing.
- No automatic ingestion pipeline, embeddings, vector storage, or retrieval yet.

**Next task at this milestone:** Task 1.4 — Tokenization & Token-aware Chunking.

### 2026-12-07 — Task 1.4: Tokenization & Token-aware Chunking

**Completed implementation**

- Added `tiktoken` as a runtime dependency in `pyproject.toml`.
- Implemented `get_encoding()` and `count_tokens()` in `supportops.ingestion.tokenizer` using model-specific encoding selection and `encode_ordinary()`.
- Added `chunk_document_by_tokens()` and `chunk_documents_by_tokens()` to the existing chunker while retaining the original character-based baseline.
- Enforced configurable token and character limits by repeatedly halving oversized character windows.
- Bounded actual character overlap to half the accepted window length, guaranteeing a positive step and no gaps between visited windows.
- Preserved exact input-text slices, offsets, parent metadata, sequential indices, deterministic chunk IDs, and non-mutation behavior.
- Added fail-fast validation for invalid settings, unmapped model names, and a one-code-point window exceeding the configured token budget.
- Added 5 tokenizer and 23 token-aware chunking test cases, bringing the defined suite to 119 cases.
- Integrated implementation into `dev` (commit `698fbfd`) without changing the `Chunk` model or HTTP contracts.

**Engineering decisions**

- Keep token counting independent from embedding API calls and external vector storage.
- Use `text-embedding-3-small` as the default encoding-selection model; leave the model configurable.
- Prefer Unicode-safe character slicing with per-window token validation over slicing and decoding token ID arrays.
- Use geometric window reduction as a simple baseline, without requiring maximal token utilization.
- Preserve the original chunking functions for future retrieval evaluation; treat tokenizer selection and API model-limit validation as separate responsibilities.

**Verification**

- [x] Static source review of tokenizer, both token-aware chunking functions, parameter validation, dependency declaration, and 28 new test cases.
- [x] Reviewed the progress and coverage invariants of the dynamic-overlap algorithm.
- [x] Project-environment verification marked complete in the committed Task 1.4 progress log (28 new cases, full 119-case suite, Ruff, mypy, and `pip check`). The independent review did not execute these tests because tiktoken was unavailable.

**Known limitations**

- The local token budget is not validated against the actual embedding model's maximum input or batch limits yet.
- Halving may underutilize the budget, and BPE token counts are not strictly monotonic with string length. The algorithm can reject a tiny budget rather than search all possible prefixes.
- Repeated tokenization can increase CPU cost; throughput has not been benchmarked.
- Character boundaries can split grapheme clusters, words, and sentences. First-use tokenizer vocabulary loading may require network access.
- IDs do not encode the chunking strategy or model; duplicate IDs and stale chunks must be managed during indexing.
- No embedding provider, Chroma storage, automated ingestion pipeline, or retrieval yet.

**Next task at this milestone:** Task 1.5 — Embedding Provider.

### 2026-12-08 — Task 1.5: Embedding Provider

**Completed implementation**

- Added the `openai` runtime dependency and independent `supportops.embeddings` package.
- Defined the `EmbeddingProvider` protocol with read-only model/dimension properties and single-text and multi-text embedding methods.
- Implemented the synchronous `OpenAIEmbeddingProvider` adapter using constructor injection of an OpenAI SDK client.
- Selected `text-embedding-3-small` with 1536-dimensional output, an application input limit of 8191 tokens, and batch sizes from 1 to 32.
- Validated every input before any API request; returned an empty list for empty input batches and passed valid text without modification.
- Implemented sequential batching, including the final incomplete batch, and reused the batch method for single-text requests.
- Validated response count, unique in-range indices, expected dimensions, and finite coordinates; restored input order using an index-to-vector mapping.
- Translated SDK API errors into `EmbeddingRequestError` with exception chaining and raised `EmbeddingResponseError` for invalid returned embedding data.
- Added a deterministic fake provider and mocked SDK tests covering contract compatibility, batching, input/response validation, and failures.
- Added 29 defined test cases (3 provider contract and 26 OpenAI adapter cases), bringing the total to 148.
- Integrated PR #12 into `dev` (commit `d01931e`) without changing API contracts.

**Engineering decisions**

- Depend on the provider protocol instead of coupling future orchestration to a specific SDK.
- Inject a configured SDK client; keep credential handling, timeout settings, and retry configuration outside the adapter.
- Use a conservative per-input token limit and bounded batches (at most 262,112 input tokens per full batch under the configured limits).
- Preserve the mapping between source text and its embedding even if the API response arrives in a different order.
- Fail the overall operation if any batch fails; previously completed remote requests are not rolled back.
- Mock the SDK for unit tests and use a deterministic fake for contract checks rather than requiring a live API or credentials.

**Verification**

- [x] Static source review of the provider protocol, adapter, exceptions, tests, and dependency declaration at commit `d01931e`.
- [x] Confirm full-checkout `pip check`, Ruff, mypy, and all 148 defined pytest cases in the project environment. The independent review could not execute the full suite because the required project dependencies were unavailable.
- [x] Optional live API smoke test using synthetic data, explicitly configured timeout and retries, and an environment-supplied API key.

**Known limitations and follow-ups**

- At this milestone both exceptions inherited directly from `Exception`. Task 1.6 resolved this follow-up by introducing the common `EmbeddingError` base.
- Only one real embedding model is supported. The adapter uses synchronous, sequential batch calls and relies on the injected client for timeouts and retries.
- Strict runtime type checks for numeric settings and deeper malformed-response validation are deferred. Validate nonzero vector norms and model/dimension compatibility at the vector storage boundary.
- SDK and other dependencies are not locked yet; verify compatible versions before release.
- Embeddings are returned in memory. Chroma persistence, indexing, retrieval, and automated ingestion orchestration are not implemented yet.

**Next task at this milestone:** Task 1.6 — Chroma Vector Store.

### 2026-12-09 — Task 1.6: Chroma Vector Store

**Completed implementation**

- Added `chromadb>=1.0,<2` and excluded `.chroma/` from Git.
- Introduced the independent `supportops.storage` package, `ChromaVectorStore`, and Pydantic `SearchHit` with `FiniteFloat` distance.
- Injected `ClientAPI` to support local ephemeral or persistent clients; created or opened `supportops_knowledge_base` with explicit embeddings and HNSW cosine configuration.
- Stored and verified collection metadata (`embedding_model`, `dimensions`) and the actual cosine distance metric; rejected invalid constructor settings and incompatible existing collections.
- Implemented `upsert`, `count`, `query`, `get_chunk_ids`, and `delete_chunks`.
- Validated input counts, duplicate chunk IDs, dimensions, finite coordinates and nonzero vectors before calling upsert. Mapped text, IDs, embeddings and eight metadata fields without losing their positional correspondence.
- Implemented vector search with a positive top-k, optional category filter, empty-collection handling and finite distances; validated nested query-response shapes, enforced equal lengths with strict zip, and reconstructed typed Chunk objects.
- Added document-scoped chunk ID lookup and deletion by explicit IDs, including an empty-delete no-op.
- Added the shared `EmbeddingError` base class, resolving the Task 1.5 follow-up.
- Added 52 defined storage/model test cases, including local Chroma CRUD, compatibility checks, validation, distance ranking, metadata filters, same-process persistent reopen, and corrupted record handling. Total defined suite: 200 cases.
- Integrated PR #13 into `dev` (commit `33fe236`) without changing the HTTP API contract. `dev` is ahead of `main` by 14 commits and behind by zero at this checkpoint.

**Engineering decisions**

- Keep vector storage separate from embedding generation and API routing; inject the Chroma client instead of creating global storage.
- Use explicit vectors and disable the automatic embedding function; never assume equal vector dimensions imply equal embedding spaces.
- Retain stable chunk IDs and use upsert for repeatable writes, with document-scoped ID lookup for later stale-record cleanup.
- Validate stored records at the application boundary and preserve Chroma's distance values and result order.
- Use actual local Chroma with synthetic three-dimensional vectors in storage tests instead of paid external embedding requests.

**Verification**

- [x] Static review of storage code, SearchHit model, exception hierarchy, dependency declaration, ignore rules, and all 52 defined storage/model test cases at `33fe236`.
- [x] Confirm the 52 storage/model cases, full 200-case pytest suite, Ruff, mypy, and `pip check` locally. The independent review environment did not have Chroma or tiktoken installed, so execution was not verified.
- [x] Verify persistence in a fresh process and complete end-to-end ingestion integration in the upcoming tasks.

**Known limitations and follow-ups**

- Upsert sends a single Chroma write batch; large imports must respect the client's maximum batch size. No atomic multi-step update, crash recovery, or concurrent-writer strategy yet.
- Repeated upsert does not remove stale chunks. The pipeline must manage deleted or changed documents and embedding-model compatibility; raw vectors cannot prove their model of origin.
- The persistence test reopens the same path in the same process; it does not establish durability across a process restart. Small synthetic ranking fixtures do not measure HNSW recall or latency at scale.
- Unique ephemeral collection names isolate test records, but explicit cleanup would reduce accumulation in longer test sessions.
- Arbitrary vectors near floating-point representation limits may require additional range/norm validation beyond finite and nonzero checks.
- A query-text retrieval service, automatic ingestion, CLI, and generative LLM integration remain planned.

**Next task:** Task 1.7 — Ingestion Pipeline and CLI.

### 2026-12-10 — Task 1.7: Ingestion Pipeline & CLI

**Completed implementation**

- Added strict Pydantic `IngestionConfig` and `IngestionResult` contracts for chunk settings and nonnegative processing counters.
- Added `IngestionPipeline` with constructor-injected `EmbeddingProvider`, `ChromaVectorStore`, and configuration; verified model identity and dimensions before ingestion.
- Composed existing loader, normalizer, token-aware chunker, embedding provider, and storage components without duplicating their processing logic.
- Loaded and validated all supported documents and rejected duplicate document IDs before writing. Processed chunks and embeddings one document at a time, with the provider's model selecting the tokenizer.
- Implemented repeatable indexing: generate embeddings, look up existing chunk IDs, upsert all new records, and remove obsolete IDs only after successful upsert. Preserved records for files absent from the input directory, including empty-directory runs.
- Added stage-specific `IngestionError` exceptions with document IDs and exception chaining. Fail fast on the first processing failure without claiming transactionality or rollback.
- Exposed read-only storage model/dimension properties and used `client.get_max_batch_size()` to batch upsert and delete operations; validated all input vectors and IDs before the first write batch.
- Added `python -m supportops.cli` using argparse as the composition root. Configured the OpenAI client with timeout=30.0 and max_retries=2, persistent Chroma storage, input options, success statistics, stderr errors, exit codes, and context-managed client cleanup.
- Added 4 storage tests, 27 pipeline/configuration cases, and 8 CLI cases, bringing the defined suite from 200 to 239 cases. Pipeline tests compose real local Chroma and text preparation with a deterministic fake provider. CLI tests use mocked dependencies and need no real API key.
- Integrated PR #14 into `dev` (commit `18301bb`). At review, `dev` was 17 commits ahead of `main` and zero commits behind. No new runtime dependencies or changes to HTTP endpoints.

**Engineering decisions**

- Keep client construction at the CLI boundary and keep pipeline orchestration independent of the OpenAI SDK.
- Retain synchronous, document-by-document processing, with separate embedding-request and storage-write batch limits.
- Prioritize preserving searchable data: prepare all embeddings before writing, upsert before deleting stale records, and preserve missing-file records until a deliberate synchronization policy exists.
- Use stable relative document IDs and sequential chunk IDs to support repeatable writes, while acknowledging that IDs are not content hashes and repeat runs still incur embedding work.
- Report processing failures instead of silently skipping failed documents; allow a successful rerun to reconcile present documents. No atomicity is promised across multiple database operations or external requests.

**Verification**

- [x] Static review of the merged pipeline, models, CLI, storage changes, and 39 added test cases at `18301bb`.
- [x] Twelve isolated checks passed for a reproduction of the reviewed IngestionConfig class (ten invalid and two valid inputs); this was not execution of the original repository test suite.
- [x] Confirm all 239 defined test cases, Ruff, mypy, and `pip check` in the project environment. Chroma and tiktoken were unavailable in the independent review environment; full test execution and live ingestion were not verified.
- [x] Verify clean installation, actual CLI execution, and persistence across a fresh process before releasing Stage 1.

**Known limitations and follow-ups**

- At the initial review, `IngestionConfig.chunk_size` used `ge=0` and the overlap error message was reversed. Both issues were corrected in `67e8987` and confirmed during release review.
- Document loading, duplicate-ID rejection, and final collection count are outside the per-document exception wrappers. Generic CLI initialization errors show the exception type rather than actionable details; improve diagnostics without exposing secrets.
- Input validation prevents writes on invalid vectors, but storage batches and stale-ID deletions are not transactional. A later failure can leave earlier batches and documents committed. Explicit partial write/delete failure and reconciliation tests were added in Task 1.8.
- The pipeline currently depends on concrete Chroma storage and uses the provider model to resolve tiktoken encoding; arbitrary provider tokenizers are not supported.
- All supported documents are loaded into memory; only embeddings and chunks are handled one document at a time. Content-hash skipping, streaming discovery, concurrent writers, and automatic rollback are deferred.
- Missing source files are not automatically removed. Relative identifiers can collide if unrelated roots share one collection. Use explicit collection separation and lifecycle policies.
- Fresh-process persistence and release verification were addressed in Task 1.8. Query-text retrieval service and LLM generation remain planned.

**Next task:** Task 1.8 — Integration Tests & Release.

### 2026-12-11 — Task 1.8: Integration Tests & Release Verification

**Completed implementation**

- Added `test_recovery_after_partial_upsert_failure` in `tests/test_ingestion_pipeline.py`: a four-chunk document is reduced to three chunks; the first two-record upsert batch executes against real Chroma, the second raises a simulated error, and stale deletion is not called. The test verifies the partially updated contents and then a successful rerun with three current records.
- Added `test_recovery_after_partial_delete_failure`: a six-chunk document is reduced to one; the first delete batch executes, the second raises an error, and the test verifies that the new record and remaining obsolete records are present. A successful rerun removes the remaining three stale IDs.
- Used `Mock(wraps=..., side_effect=[DEFAULT, original_error])` and scoped monkeypatching to exercise real storage operations and verify exception chaining without adding production-only failure hooks.
- Added `tests/test_persistence.py`, launching separate writer and reader Python processes sequentially with `sys.executable`, a temporary Chroma directory, and a timeout. The reader validates two stored records, configuration, complete Chunk metadata, ranking, cosine distances, and category filtering after the writer exits.
- Updated package metadata to version `0.2.0`; no new runtime dependencies or public HTTP API changes.
- Merged PR #15 into `dev` (`dead48e`). At review, `dev` was 19 commits ahead of `main` and zero behind. The three additional test cases bring the defined suite from 239 to 242.

**Verification**

- [x] Static review of release commit `dead48e`, both partial-failure scenarios, subprocess persistence test, package version, and prior IngestionConfig fixes.
- [x] Full pytest suite, Ruff lint/format checks, mypy, and pip dependency checks — maintainer-reported successful.
- [x] Clean virtual environment installation and version verification — maintainer-reported successful.
- [x] Live CLI smoke test against fictional knowledge-base documents — maintainer-reported successful.

The maintainer confirmed that all release checks passed. Exact command output and measured live-ingestion counts were not provided; the independent review did not execute the full suite because Chroma and tiktoken were unavailable in that environment.

**Engineering decisions and remaining limitations**

- Verify the real intermediate database state, not just mock call counts. Repeatable indexing and deterministic IDs support reconciliation after successful retries, but the pipeline is not transactional and does not provide automatic rollback.
- Separate processes test persistence across normal process exit; abrupt termination, crash durability, concurrent writers, and recovery from every failure mode remain outside this release's guarantees.
- Keep the current synchronous local ingestion architecture and defer dependency locking, structured logging, production configuration, concurrency controls, and deployment to later stages.
- The HTTP `/chat` endpoint remains a stub. Stage 2 will introduce query-text retrieval, context construction, grounded generation and source citations.

**Release publication**

- Commit the updated README and progress log to `dev`.
- Merge `dev` into `main` with a merge commit after verification, publish `main`, and create an annotated `v0.2.0` tag at the released commit.
- Fast-forward `dev` to the milestone merge before starting Stage 2. Git history and the remote tag are the authoritative evidence of publication; the documentation is prepared before those operations.

**Publication confirmed:** annotated tag `v0.2.0` points to `de2389c`; `main` and `dev` were synchronized at that commit before Stage 2 development.

**Next task at this milestone:** Stage 2.1 — Query Embedding & Retrieval Service.

### Stage 1 Checklist

- [x] Knowledge base, Document model, loader, and loader tests implemented.
- [x] Conservative text normalization and normalization tests implemented.
- [x] Character-based chunking, Chunk model, metadata propagation, and tests implemented.
- [x] Model-specific tokenization, token-aware character slicing, dynamic overlap, and tests implemented.
- [x] Embedding provider protocol, OpenAI adapter, batching, validation, and test doubles implemented; follow-ups recorded above.
- [x] Chroma vector storage, similarity queries, filtering, deletion, and tests implemented.
- [x] Ingestion pipeline, CLI, storage batching, and integration tests implemented.
- [x] Failure recovery, cross-process persistence, documentation, version `0.2.0`, and local release verification.

## Stage 2 — Basic RAG

### 2026-12-15 to 2026-12-16 — Task 2.1: Query Embedding & Retrieval Service

**Completed implementation**

- Introduced `supportops.storage.protocols.VectorSearchStore`, a narrow structural protocol exposing read-only model/dimension properties and vector search.
- Implemented `supportops.services.retrieval.RetrievalService` with constructor-injected `EmbeddingProvider` and `VectorSearchStore`; verified model identity and dimensions before external calls.
- Validated and trimmed query text (1–2000 characters), strictly validated `top_k` (1–20, excluding `bool`), and validated optional nonblank category filters before generating embeddings.
- Generated one query embedding via `embed_text()` and forwarded the returned vector, top-k, and category to `store.query()`; preserved returned SearchHit order, distances, and metadata.
- Added `RetrievalError` in `supportops.services.exceptions`; translated `EmbeddingError` and vector-search exceptions using stage-specific messages and exception chaining. Preserved provider input `ValueError` and distinguished empty results from failures.
- Added `tests/test_retrieval_service.py` with 36 defined cases: 3 constructor compatibility, 19 input validation, 4 successful retrieval, 5 error handling, and 5 real local Chroma integration cases. Total defined suite: 278 cases.
- Used spec-constrained mocks, call assertions, exception injection, and a deterministic three-dimensional fake embedding provider for tests without paid API requests.
- Integrated the implementation into `dev` at commit `7d372a1` (four new files). At review, `dev` was one commit ahead of `main` and zero behind. No new runtime dependencies or changes to existing HTTP contracts.

**Engineering decisions**

- Depend on the minimum read-only storage protocol rather than concrete Chroma storage; keep write operations outside the retrieval interface.
- Reuse Stage 1 embedding and vector search implementations rather than duplicate their validation or storage logic.
- Keep synchronous execution, preserve ranking, and defer distance thresholds, deduplication, context construction, and generation to later tasks.
- Distinguish successful empty results from operational failures, preserve original exception causes, and avoid calling the vector store after embedding failure.
- Omit an extra pre-embedding collection count; an empty collection may still incur an embedding request.

**Verification**

- [x] Reviewed the four merged source/test files and branch comparison at `7d372a1`.
- [x] Reviewed constructor validation, input boundaries, dependency forwarding, result preservation, exception chaining, and real local Chroma integration scenarios.
- [x] Local pytest suite (278 defined cases) passed, maintainer-reported on 2026-12-16.
- [x] Ruff lint/format, mypy, and pip dependency checks passed locally, maintainer-reported.

**Known limitations and follow-ups**

- `ChatRequest` and `RetrievalService` duplicate some validation limits; consider shared rules during HTTP integration.
- `store.query()` failures are caught broadly because the current storage adapter has no dedicated application-level exception hierarchy. Consider a narrower contract later.
- The service is synchronous; no retrieval caching, distance threshold, reranking, or production-scale ANN benchmark is implemented.
- Synthetic fixtures verify orchestration and search behavior, not real-world embedding quality or grounded answer accuracy.
- `POST /chat` still returns a fixed response. Context construction, LLM generation, citation validation, and abstention remain planned.

**Next task:** Task 2.2 — Context Construction & Token Budget.

### 2026-12-16 — Task 2.2: Context Construction & Token Budget

**Completed implementation**

- Added `supportops.context` with `ContextResult` and `ContextBuilder` in separate model and builder modules.
- Implemented strict nonnegative token-count validation and cross-field empty/nonempty consistency in `ContextResult` without invoking the tokenizer from the model.
- Validated a trimmed nonblank tokenizer model and a positive integer `max_tokens` (default 2000); rejected boolean and other invalid types. Resolved the tokenizer in the constructor and chained unknown-model errors from `KeyError`.
- Reused model-specific `count_tokens()` from the ingestion tokenizer module. Counted the entire candidate context, including numbered source headers and separators, before accepting each block.
- Implemented first-occurrence deduplication by `chunk_id`, ordered greedy selection and skip-oversized behavior. A repeated ID is skipped even when its first occurrence did not fit the budget.
- Preserved original ranking, complete chunk content, metadata and distances in selected hits. Returned sequential source labels, the full formatted context, and its exact local token count. Empty selections return empty text, an empty list and zero tokens.
- Added `tests/test_context_builder.py` with 35 test functions and 57 defined cases: 16 constructor, 15 model-validation, 3 formatting, 10 token-budget, 5 deduplication/ranking and 8 reliability/Unicode cases. Total defined suite: 335 cases.
- Covered exact and one-token-short budget boundaries, formatting overhead, first/middle oversized chunks, duplicate IDs after a rejected candidate, non-mutation, independent repeated builds, Unicode and literal special-token-like text using synthetic SearchHit objects and real tiktoken encodings.
- Merged PR #18 into `dev` (`28b5f02`). At review, `dev` was three commits ahead of `main` and zero behind. No runtime dependencies or existing HTTP contracts changed.

**Engineering decisions**

- Separate context construction from retrieval, prompting, generation and citation validation. Keep tokenizer reuse explicit and avoid introducing a new framework.
- Count complete candidate strings rather than summing individual token counts; this handles headers, separators and BPE boundary changes consistently with the selected local encoding.
- Prefer complete chunks and input-order preservation to truncation or globally optimal context packing. Skip oversized candidates and continue, accepting that smaller and potentially less relevant chunks can replace omitted ones.
- Deduplicate by stable chunk identifiers rather than document ID or text similarity. Preserve all accepted source metadata for later citation mapping.
- Keep each build independent; use a configurable fixed context-only budget as a baseline before full-request token accounting.

**Verification**

- [x] Static review of the four new files, PR #18 merge and branch comparison at `28b5f02`.
- [x] Reviewed constructor and result validation, token-count invariants, formatting, selection, deduplication, input preservation and 57 defined new test cases.
- [x] Local pytest suite (335 defined cases) passed, maintainer-verified. The maintainer confirmed that tests are run before each implementation commit.
- [x] Ruff lint/format, mypy, and pip dependency checks passed locally, maintainer-reported.

Local verification is recorded from the maintainer's pre-commit checks. Independent CI is a separate future milestone.

**Known limitations and follow-ups**

- The budget covers only the formatted retrieved context, not complete request framing, instructions, user messages or output reserves. Full-request budgeting is deferred to RAG integration.
- Full-candidate tokenization repeats work; the current baseline prioritizes correctness and is reasonable for retrieval top-k of at most 20. The builder itself does not restrict input hit count.
- Greedy skip-oversized selection is not globally optimal and may omit relevant evidence. Duplicate IDs are excluded, but text overlap and semantic duplicates remain.
- Tokenizer resolution verifies a local mapping, not live model availability. Tokenizer vocabulary loading may require an initial network download. The tokenizer module currently resides in the ingestion package.
- The result model validates field consistency at construction; nested models remain mutable. Exact token counts are enforced by the builder, not recalculated by the model.
- Source formatting is not a security boundary. Prompt injection handling, grounded generation, relevance thresholds, citation validation and abstention remain planned. `POST /chat` remains a stub.

**Next task:** Task 2.3 — Prompt Engineering & Grounding.

### 2026-12-16 — Task 2.3: Prompt Engineering & Grounding

**Completed implementation**

- Added `supportops.prompts` with a provider-independent `PromptResult`, a static `SUPPORT_ASSISTANT_INSTRUCTIONS` constant, and a stateless `PromptBuilder`.
- Validated nonblank result messages without changing valid string contents; enforced trimmed query length of 1–2000 characters and the `ContextResult` input type.
- Defined application-owned policies for scope, evidence-based factual claims, inline citations, insufficient and contradictory evidence, untrusted reference material, language and response style, and truthful action claims.
- Serialized the dynamic question, unmodified context text, and sequential allowed source identifiers with standard-library JSON and `ensure_ascii=False`. Generated the source allowlist from selected hits instead of parsing untrusted document text.
- Preserved empty-context handling, Unicode, special characters, input objects, deterministic behavior, and independence of consecutive calls.
- Added `tests/test_prompt_builder.py` with 19 test functions and 38 defined cases, bringing the defined suite to 373. Tests exercise result validation, input boundaries, JSON structure, source identifiers, direct and indirect injection containment at the serialization boundary, round-tripping, Unicode, non-mutation, and deterministic builds.
- PR #19 was originally squash-merged into `main` (`cc4c874`) instead of `dev`. The review confirmed that the reviewed tree differs from the previous `dev` revision (`aabe808`) only by the five new prompt/test files. The five prompt/test files were then integrated into `dev`, and the `main` tree was restored to the stable `v0.2.0` release without rewriting Git history. No new runtime dependencies or public API changes.

**Engineering decisions**

- Keep provider-specific message conversion in the future LLM adapter, not in the prompt builder.
- Separate trusted static instructions from dynamic user/document data. Use standard serialization instead of manual interpolation into JSON or privileged messages.
- Derive the allowed source list from selected hits; do not trust source markers embedded in document text.
- Define abstention and citation instructions now, while deferring programmatic enforcement and model evaluation to later tasks.
- Keep the builder stateless and independent of external services. Treat serialized user data as untrusted even when it is valid JSON.

**Verification**

- [x] Reviewed PR #19, commit `cc4c874`, the five new files, and exact tree differences from the previous `dev` revision.
- [x] Reviewed the developer policy, strict query boundaries, source allowlist, empty context, JSON round-trip, and test scenarios.
- [x] Local pytest suite (373 defined cases) passed, maintainer-reported.
- [x] Ruff lint/format, mypy, and pip dependency checks passed locally, maintainer-reported.

**Known limitations and follow-ups**

- The builder verifies input types but assumes the internal `ContextResult` has consistent source text and selected-hit ordering. Synthetic unit-test contexts use placeholder token counts; add real ContextBuilder-to-PromptBuilder integration tests in Task 2.7.
- Valid JSON and separate instructions protect serialization boundaries, not guaranteed model behavior. Fake allowed source labels within document text, semantic misattribution, unsupported claims, and adversarial behavior still need downstream validation and evaluation.
- Prompt rules do not enforce permissions or tool confirmation. These must be enforced by the application before any side effect.
- The context budget is not the full request budget; account for prompt serialization, instructions, request framing and reserved output tokens during integration.
- `POST /chat` remains a stub. LLM generation, citation validation, and programmatic abstention remain planned.

**Next task:** Task 2.4 — OpenAI Responses API & LLM Provider.

### 2026-12-17 — Task 2.4: OpenAI Responses API & LLM Provider

**Completed implementation**

- Added the `supportops.llm` package with provider-independent models, `LLMProvider` protocol, an application exception hierarchy, and a concrete synchronous `OpenAILLMProvider`.
- Implemented strict nonblank `GeneratedAnswer` with forbidden extra fields, `TokenUsage` with strict nonnegative counts and a total-token consistency check, and `LLMResult` with validated answer, actual model and response ID, and optional usage.
- Defined the minimal provider protocol (`model` and `generate`) independently of the OpenAI SDK. Injected the configured SDK client and validated a trimmed model and positive integer output budget; defaults are `gpt-4o-mini` and 512 output tokens.
- Converted PromptResult to separate developer and user messages using typed SDK input. Called Responses API with strict JSON Schema derived from GeneratedAnswer, `store=False`, and the configured model and output budget.
- Validated response status before parsing; distinguished incomplete responses and refusal content, rejected unsupported output items including tool calls, permitted reasoning items, and required exactly one completed assistant message with one nonblank output_text item.
- Parsed generated JSON with Pydantic, mapped response metadata and optional usage, and translated expected API/validation errors into typed LLM exceptions with exception chaining. No application-level retry loop; unexpected programming errors propagate.
- Added `experiments/llm_smoke.py`, a manual synthetic-evidence integration path through ContextBuilder, PromptBuilder and the real LLM adapter, with explicit client timeout and zero SDK retries. It does not invoke retrieval or Chroma and requires a configured API key for live execution.
- Added `tests/test_llm_provider.py` (16 functions, 61 defined cases) and `tests/test_openai_llm_provider.py` (30 functions, 83 defined cases). Total: 46 new test functions, 144 new cases, 517 defined cases across the repository.
- Tests cover model/protocol/exception contracts, parameter validation, message roles and exact request options, structured JSON, optional metadata, response status and refusal handling, unsupported outputs, invalid generated data and usage, request failures, preserved exception causes, and propagation of unexpected programming errors. Tests mock generation using synthetic SDK objects instead of paid requests.
- PR #20 merged into `dev` at `7245da8`; `main` at `16df131` still has identical file content to `v0.2.0`. No new runtime dependencies or HTTP contract changes.

**Engineering decisions**

- Keep SDK dependencies inside the concrete adapter. Separate model-generated fields from trusted API metadata and use a structural contract for fake providers and future integrations.
- Use `responses.create()` with strict JSON Schema and explicit manual validation to make response status, content handling and exception boundaries visible. Do not treat schema validity as proof of groundedness.
- Validate response state and refusal before deserializing generated JSON. Reject unsupported tool calls rather than execute them. Preserve full answer text, including inline citations, for downstream processing.
- Reuse SDK timeout and retries configured by the caller, avoiding multiplicative retry loops. Keep provider-specific failures behind typed application errors.
- Keep live generation opt-in and separate from reproducible automatic tests. Retain actual usage when available; do not invent zero usage when the API omits metadata.

**Verification**

- [x] Static review of the merged implementation, experiment, test sources and PR #20 branch target.
- [x] Local pytest suite (517 defined cases) passed, maintainer-reported.
- [x] Ruff lint and format checks passed locally, maintainer-reported.
- [x] mypy and pip dependency checks passed locally, maintainer-reported.
- [x] Verified `main` file content matches the stable `v0.2.0` tag and implementation is in `dev`.
- [x] Manual live LLM smoke-test script implemented and source-reviewed; it is outside the automated suite.

The maintainer confirms that automated tests and local quality checks pass before each implementation commit. This applies to the completed Stage 2 tasks, including Tasks 2.1–2.4. CI and manual live API execution are separate verification activities.

**Known limitations and follow-ups**

- The synchronous adapter accepts a deliberately narrow output shape: one completed assistant message with one text item. Streaming, tool calling, and other output items are future work.
- Full-request token allocation, end-to-end deadlines, detailed usage telemetry and incomplete-response diagnostics remain follow-ups. JSON Schema is constructed per call; optimization is deferred until measured.
- Successful JSON validation does not verify factual claims, citation support or resistance to prompt injection. Source identifiers remain in the answer text; relevance policy, programmatic citation validation and abstention follow in Task 2.5.
- `POST /chat` still returns a fixed response. End-to-end orchestration, HTTP integration and release checks follow in Tasks 2.6–2.7.

**Next task:** Task 2.5 — Source Citations & Abstention.

### 2026-12-18 — Task 2.5: Source Citations & Abstention

**Completed implementation**

- Added `supportops.retrieval.relevance.filter_relevant_hits`: validates a finite numeric cosine-distance threshold in [0, 2], rejects boolean and nonnumeric values, applies an inclusive comparison, preserves rank order and does not mutate input.
- Added `supportops.citations.validator.CitationValidator` and `CitationValidationError`. The validator scans for recognizable citation starts, requires exact `[Source N]` syntax with positive ASCII integers and no leading zeros, and rejects unrecognized source numbers or malformed recognized markers.
- Source mapping is derived exclusively from the final `ContextResult.selected_hits`; returns labeled document paths in order of first citation, deduplicating repeated source labels while retaining different chunk labels for the same document.
- Extended `GeneratedAnswer` and `LLMResult` with a required shared `LLMStatus` literal (`answered`, `abstained`). The OpenAI adapter propagates the generated status with the existing response metadata and usage; developer instructions define full/partial answers and evidence-based abstention while preserving grounding and trust boundaries.
- Added `AnswerDecision` and `AbstentionReason` with cross-field checks: accepted answers require sources; abstained answers must have an empty source list; answer text cannot be blank.
- Added `AnswerValidator.validate` and `AnswerValidator.abstain`. Decisions prioritize empty selected context, model abstention, invalid citations and missing citations; accepted answers preserve the original text and resolved sources. Fail-closed abstention uses a fixed application-owned English fallback and discards rejected model output.
- Added 93 defined cases in three new suites: `test_relevance.py` (11 functions, 21 cases), `test_citation_validator.py` (17 functions, 45 cases), and `test_answer_validator.py` (15 functions, 27 cases).
- Updated existing tests: prompt-builder suite now has 40 cases (21 functions), LLM models/provider suite 85 cases (23 functions), OpenAI LLM adapter suite 98 cases (35 functions). Together these add 41 cases relative to the Task 2.4 versions.
- Total: 57 additional test functions and 134 additional defined cases; 651 defined cases across the repository. Tests use synthetic data and mocked LLM generation; the new standalone validators do not require Chroma or paid model calls.
- PR #21 merged into `dev` at `815d6dc` on 2026-12-18. Stable `main` at `16df131` has identical file content to `v0.2.0`. No runtime dependency, package-version or HTTP schema changes.

**Engineering decisions**

- Separate ranking from an absolute relevance policy. The distance threshold remains caller-supplied, rather than treating top-k or an arbitrary fixed threshold as proof of evidence.
- Build the source allowlist from selected hits, not raw retrieved hits or model-generated paths. Keep explicit labels alongside document paths so citations remain traceable when the model refers to them out of order.
- Use deterministic structural citation validation and a typed answer status instead of interpreting natural-language abstention text. Application abstention is distinct from transport failure, incomplete responses and SDK refusal.
- Fail closed on recognized citation format or mapping violations; avoid returning unsupported text after simply removing an invalid marker. Keep generation and validation separate from orchestration.
- Enable the next task to abstain before generation when no context survives, avoiding a generative call. Retrieval and embedding may already have incurred latency and cost.

**Verification**

- [x] Source and test review of the merged Task 2.5 implementation and PR #21.
- [x] Local pytest suite (651 defined cases) passed, maintainer-reported.
- [x] Ruff lint and format checks passed locally, maintainer-reported.
- [x] mypy and pip dependency checks passed locally, maintainer-reported.
- [x] Merge into `dev` verified; stable `main` file tree matches `v0.2.0`.

Local checks are recorded as passed based on the maintainer's confirmation. The case count is derived from the test definitions and parametrization; independent CI has no run recorded for this merge commit.

**Known limitations and follow-ups**

- Structural checks verify recognized marker syntax and membership, not semantic relevance, claim coverage or factual correctness. Noncanonical references without a recognized marker start can be missed alongside valid citations; semantic and adversarial evaluation are planned for Stage 4.
- The cosine-distance threshold requires calibration against labeled retrieval and answer-quality data. Lower distance is a ranking signal, not a correctness probability.
- The fixed abstention fallback is English-only; richer source provenance, localization and reason telemetry remain follow-ups.
- `POST /chat` remains a stub. Relevance filtering, empty-context short-circuiting, prompt construction, generation, validation, application error mapping and dependency wiring must be combined in Task 2.6. End-to-end verification and release publication remain Task 2.7.

**Next task:** Task 2.6 — RAG Service & POST /chat Integration.

### 2026-12-20 — Task 2.6: RAG Service & POST /chat Integration

[PR #22](https://github.com/JesseJestem/SupportOps-RAG-Agent/pull/22) merged feature commit `c602489` into `dev` at `0b87171`. The stable branch remains at `16df131`. The package version stays at `0.2.0` until the Stage 2 release.

**Completed implementation**

- Replaced the fixed chat response with a synchronous ChatService that retrieves ranked hits, applies the inclusive distance cutoff, builds a token-budgeted context, generates an answer and validates citations against that same context.
- Added an early return for empty selected context. This avoids prompt construction and generation even when retrieval found hits that were later filtered or skipped.
- Kept request-specific data local to each call. The public ChatResponse exposes only answer and sources. Rejected model output is replaced by the standard fallback.
- Added a frozen AppConfig with validated model identifiers, collection settings, token limits, distance, timeout and retry configuration. The current distance cutoff is 0.6. Credentials remain external.
- Implemented build_chat_service with ExitStack, a shared OpenAI client, persistent Chroma, provider compatibility checks and registered cleanup on failure or shutdown. Ingestion stays separate from server startup.
- Added create_app, an injectable service factory and lifespan management. The route obtains the application-scoped service through get_chat_service. Tests can start the app without production clients.
- Mapped retrieval and LLM request errors to HTTP 503 and upstream response errors to HTTP 502 with generic details. Request validation returns 422. Accepted answers and application abstentions return 200.
- Added `experiments/rag_smoke.py` for manual inspection of four questions through the service. It exercises the configured providers and index directly.

**Verification**

- [x] Reviewed merged implementation and tests for PR #22.
- [x] Local pytest suite passed, maintainer-reported. The source defines 844 cases across 24 modules, up from 651 (+193).
- [x] Local Ruff, mypy and pip checks passed, maintainer-reported.
- [x] Local server log shows successful startup and HTTP 200 for Swagger UI, the OpenAPI schema and a chat request.

The four new or revised suites define 213 cases across 90 test functions. They cover ChatService (53), the HTTP layer and lifespan (34), runtime configuration (95), and dependency construction and cleanup (31). The total increase accounts for the previous chat tests replaced in this task.

**Release follow-ups**

- Exercise the full HTTP path with real local Chroma and deterministic providers. Verify source mapping, empty-context behavior, concurrent request isolation and recovery after failures.
- Review SDK refusal handling. LLMRefusalError currently inherits the HTTP 502 mapping, while generated abstention returns HTTP 200.
- Verify a clean installation and release checks before publishing v0.3.0. Threshold calibration and semantic evaluation remain in Stage 4. End-to-end deadlines and overload protection remain Stage 5 topics.

**Next task:** Task 2.7 — Integration Tests & Release v0.3.0.

### 2026-12-21 — Task 2.7: RAG integration and release preparation

[PR #23](https://github.com/JesseJestem/SupportOps-RAG-Agent/pull/23) merged into `dev` at `b7d48f9`.

- Added deterministic embedding and generation providers with synchronized call tracking. The test application uses the real chat, retrieval, context, prompt and validation components with a temporary persistent Chroma collection per test.
- Verified prompt contents, citation ordering and deduplication, top-k, token-budget selection, Japanese input and early abstention without generation.
- Exercised error redaction and successful follow-up requests after retrieval and generation failures. The HTTP route now returns a fixed refusal and empty sources with HTTP 200 for LLMRefusalError. Other invalid upstream responses remain HTTP 502.
- Forced two generation calls to overlap with a barrier. Covered simultaneous success, isolated failure and subsequent service recovery.
- Local tests passed, as reported by the maintainer. The source defines 873 cases across 27 test modules, up from 844. The new suites add 18 pipeline, 9 failure and 2 concurrency cases.
- Prepared package version `0.3.0`. Verify the installed version after reinstalling the package.

**Release checklist**

- [x] Local tests and release checks passed, as reported by the maintainer.
- [x] Merged `dev` into `main` through [PR #24](https://github.com/JesseJestem/SupportOps-RAG-Agent/pull/24) and verified the release revision.
- [x] Published the annotated tag and GitHub release, then synchronized `dev`.

**2026-12-21 — Publication confirmed**

The annotated tag [v0.3.0](https://github.com/JesseJestem/SupportOps-RAG-Agent/releases/tag/v0.3.0) resolves to [`4cec55c`](https://github.com/JesseJestem/SupportOps-RAG-Agent/commit/4cec55c965dfd60ca81a45e62452f304cbac40a9). Both branches pointed to that commit at release verification. Package metadata declares `0.3.0`. The release contains 873 defined test cases across 27 test modules.

**Next milestone — Stage 3**

Start with the contract for read-only knowledge search. Ticket creation, explicit confirmation and idempotency remain planned.

### Stage 2 Checklist

- [x] Task 2.1 — Query Embedding & Retrieval Service.
- [x] Task 2.2 — Context Construction & Token Budget.
- [x] Task 2.3 — Prompt Engineering & Grounding.
- [x] Task 2.4 — OpenAI Responses API & LLM Provider.
- [x] Task 2.5 — Source Citations & Abstention.
- [x] Task 2.6 — RAG Service & POST /chat Integration.
- [x] Task 2.7 — Integration tests and refusal handling.
- [x] Release v0.3.0.

## Roadmap

| Stage | Milestone | Status |
|---|---|---|
| 0 | Setup & Architecture | Implementation complete |
| 1 | Document Ingestion | Complete; v0.2.0 published |
| 2 | Basic RAG | Complete, v0.3.0 published |
| 3 | Agent & Tool Calling | Next |
| 4 | Evaluation & Testing | Planned |
| 5 | Production Readiness | Planned |
| 6 | Portfolio & Interview | Planned |
