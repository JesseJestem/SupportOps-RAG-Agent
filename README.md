# SupportOps RAG Agent

SupportOps answers SaaS support questions from a fictional knowledge base. The agent can search again when evidence is missing or prepare a support ticket for review. Only an explicit confirmation writes a mock ticket to SQLite.

## API

| Route | Behavior |
|---|---|
| `GET /health` | Check that the API is running. |
| `POST /chat` | Retrieve once and return an answer with sources or an abstention. |
| `POST /agent/chat` | Return an `answer`, `abstention` or `pending_action` in the `kind` field. |
| `POST /actions/{action_id}/confirm` | Create a local ticket or return the same ticket on retry. |
| `POST /actions/{action_id}/cancel` | Cancel a pending action. Repeated cancellation succeeds. |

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

Both chat routes use the same Chroma index and citation checks. Basic chat skips generation when retrieval yields no usable evidence. The [agent loop](src/supportops/agents/loop.py) lets the model choose a tool within a limit of four model steps and three tool calls. Each search adds only new evidence and preserves existing citation numbers.

The [action service](src/supportops/actions/service.py) checks permission before saving a proposal and again on confirmation. The [SQLite store](src/supportops/actions/store.py) checks ownership and commits the ticket and status change in one transaction. A unique constraint allows one ticket per action ID.

## Quickstart

Use Python 3.12+ and Git. Run these commands in PowerShell or Bash.

```bash
git clone https://github.com/JesseJestem/SupportOps-RAG-Agent.git
cd SupportOps-RAG-Agent
python -m venv .venv
```

For the latest development build, run `git switch dev` before installing dependencies.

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

**Both platforms**

Run from the repository root. Copy [.env.example](.env.example) to `.env` if you want to use the agent. Keep the API key in your shell. Set `SUPPORTOPS_DEMO_TOKEN` in the file to a private random token. For a second identity with read-only access, set `SUPPORTOPS_READONLY_TOKEN` to a different value. Generate each value locally with `python -c "import secrets; print(secrets.token_urlsafe(32))"`. Keep the file out of Git.

Without either token, the agent and action routes return 503. Basic chat and health remain available.

```bash
python -m pip install -e ".[dev]"
python -m supportops.cli
python -m uvicorn supportops.main:app --env-file .env
```

Omit `--env-file .env` if you skipped the file.

## Try the agent

Open [Swagger UI](http://127.0.0.1:8000/docs), select **Authorize** and enter the demo token without the Bearer prefix. Send these requests separately to `POST /agent/chat`.

```json
{"message":"How long does a password reset link last?"}
```

Expect an answer with a citation to the reset guide.

```json
{"message":"Please create a support ticket. My password reset email never arrived."}
```

Review the proposed title and description. Copy the returned `action_id` into the confirm or cancel route and submit without a request body. Pending proposals expire after 15 minutes. No external help desk receives a ticket.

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
- Demo tokens identify two fixed users. Anyone sharing a token shares its identity. `/chat` and `/health` are public.
- Chat runs synchronously and has no end-to-end deadline.

## Roadmap

1. Publish a reproducible evaluation of retrieval, answers and abstention.
2. Package the service with Docker and add structured logging.
3. Host a demo with fictional data.

## Tech stack

Python, FastAPI, Pydantic, OpenAI Responses API (GPT-6 Luna), Chroma, tiktoken, pytest, GitHub Actions · [Architecture](docs/architecture.md) · [Progress](PROGRESS.md) · [MIT license](LICENSE)
