# SupportOps RAG Agent

SupportOps answers SaaS support questions using a knowledge base of fictional help documents. If the answer lacks a valid citation to a retrieved document in the model’s context, the API abstains.

**Status** · v0.3.0 supports indexing and chat with citations. Development builds use GPT-6 Luna and automated CI. A standalone search tool is implemented but not connected to `/chat` yet. Ticket creation is planned.

## Example

Illustrative request to `POST /chat` and two possible responses. The [password reset guide](data/knowledge_base/account/password_reset.md) gives the expiry time. Source numbers depend on the selected chunks.

```json
{"message": "How long does a password reset link last?", "top_k": 5}
```

With a valid citation

```json
{
  "answer": "The link expires after 30 minutes. [Source 1]",
  "sources": ["Source 1: account/password_reset.md"]
}
```

Without usable evidence

```json
{
  "answer": "I don't have enough information in the knowledge base to answer this question reliably.",
  "sources": []
}
```

## How it works

```mermaid
flowchart TD
    I["Index documents offline"] --> V["Chroma index"]
    V --> R["Retrieve top k chunks"]
    Q["Question"] --> R
    R --> D["Filter by cosine distance"]
    D --> C["Build token-budgeted context"]
    C -->|Empty| A["Abstain"]
    C -->|Has evidence| L["Generate with LLM"]
    L --> K{"Answered with valid citations?"}
    K -->|Yes| S["Answer with sources"]
    K -->|No| A
```

## Key engineering decisions

- Build the source list from selected chunks so labels inside document text cannot add sources. [Prompt builder](src/supportops/prompts/builder.py) · [Citation validator](src/supportops/citations/validator.py)
- Skip generation when no chunks fit the context so the application avoids an unnecessary model request. [Chat service](src/supportops/services/chat.py)
- Replace the whole answer when a citation fails validation or none is present. Removing a bad label would leave the claim in place. [Answer validator](src/supportops/answers/validator.py)
- Upsert new chunks before deleting stale ones so the old data stays available if the first write fails. [Ingestion pipeline](src/supportops/ingestion/pipeline.py)
- Define providers with Python protocols so tests can inject substitutes and avoid paid calls. [Embeddings](src/supportops/embeddings/provider.py) · [Generation](src/supportops/llm/provider.py)
- Configure the generation model, reasoning effort and context encoding independently. [Configuration](src/supportops/config.py) · [Context builder](src/supportops/context/builder.py)

## Quickstart

Use Python 3.12+ and Git. Run these commands in PowerShell or Bash.

```bash
git clone https://github.com/JesseJestem/SupportOps-RAG-Agent.git
cd SupportOps-RAG-Agent
python -m venv .venv
```

The `main` branch contains the stable release. To try the latest development changes, run `git switch dev` before installing dependencies.

On Linux or macOS, use `python3` if needed. Activate the environment and enter your API key at the hidden prompt. Indexing and live chat can incur charges.

**Windows PowerShell**

```powershell
.\.venv\Scripts\Activate.ps1
$env:OPENAI_API_KEY = [System.Net.NetworkCredential]::new('', (Read-Host 'OpenAI API key' -AsSecureString)).Password
```

**Linux / macOS (Bash)**

```bash
source .venv/bin/activate
read -rs -p 'OpenAI API key: ' OPENAI_API_KEY
export OPENAI_API_KEY
echo
```

**Both platforms** — run from the repository root so indexing and chat use the same database.

```bash
python -m pip install -e ".[dev]"
python -m supportops.cli
python -m uvicorn supportops.main:app
```

In a second terminal, run this command. In Windows PowerShell use `curl.exe` in place of `curl`. Piping the body avoids quoting issues.

```bash
echo '{"message":"How long does a password reset link last?"}' | curl -sS -H "Content-Type: application/json" --data-binary '@-' http://127.0.0.1:8000/chat
```

## Testing and CI

[GitHub Actions](.github/workflows/ci.yml) runs dependency checks, linting, formatting, static type checks and tests on pushes and pull requests targeting `dev` and `main`.

Automated tests use substitute providers and local Chroma without paid model calls. An uncached first run downloads the tokenizer vocabulary through tiktoken.

- Check dependencies with `python -m pip check`.
- Check style with `python -m ruff check .` and `python -m ruff format --check .`.
- Check types with `python -m mypy src tests experiments`.
- Run tests with `python -m pytest -q`.

[Integration tests](tests/integration/) cover source mapping, abstention, failure recovery and overlapping requests.

## Evaluation

Retrieval and answer quality have yet to be measured. The cosine distance cutoff of 0.6 is uncalibrated. Planned measures include Recall@K, mean reciprocal rank (MRR), groundedness and abstention accuracy.

## Limitations

- Citation checks can confirm a source label even when the passage does not support the claim.
- The context budget excludes instructions, request framing and output tokens.
- Local token counts are estimates and may differ from API usage.
- Reindexing retains documents removed from disk.
- The API has no authentication or authorization layer.
- Chat runs synchronously and has no end-to-end deadline.

## Roadmap

1. Connect tool calls to a bounded agent loop and require confirmation for mock tickets.
2. Publish a reproducible evaluation of retrieval, answers and abstention.
3. Package the service with Docker and add structured logging.
4. Host a demo with fictional data.

## Tech stack

Python, FastAPI, Pydantic, OpenAI Responses API (GPT-6 Luna on `dev`), Chroma, tiktoken, pytest, GitHub Actions · [Architecture](docs/architecture.md) · [Progress](PROGRESS.md) · [MIT license](LICENSE)