# Progress

## Now

- **Chat** — Use `/chat` for a single retrieval pass or `/agent/chat` for bounded tool calls. Both routes validate citations against the selected evidence.
- **Actions** — The agent can prepare a mock ticket. Its owner can confirm or cancel it. SQLite keeps the result across application restarts.
- **Testing** — HTTP tests use real authentication and temporary SQLite databases with a substitute agent loop. GitHub Actions runs without paid model calls.
- **Next** — Compare the two routes on the same labeled support questions.

## Milestones

| Version | Date | What the system can do |
|---|---|---|
| [v0.1.0](https://github.com/JesseJestem/SupportOps-RAG-Agent/tree/v0.1.0) | 2026-12-01 | Serve a health check and validate chat requests through FastAPI. |
| [v0.2.0](https://github.com/JesseJestem/SupportOps-RAG-Agent/tree/v0.2.0) | 2026-12-11 | Index local documents in Chroma and remove obsolete chunks when a document changes. |
| [v0.3.0](https://github.com/JesseJestem/SupportOps-RAG-Agent/tree/v0.3.0) | 2026-12-21 | Answer support questions with source paths and abstain when evidence or citations are missing. |

## Decisions and lessons

| Problem | Choice | Trade-off |
|---|---|---|
| Character counts cannot predict token use. | Shrink the character window until its text fits the token limit. | Repeated tokenization costs CPU time and can leave space unused. |
| A failed update could leave a document empty. | Write replacement chunks before deleting stale IDs. | A partial failure can leave old and new chunks together until a successful rerun. |
| A large passage can crowd out shorter evidence. | Keep whole chunks in rank order and skip any that do not fit. | A useful passage can be omitted. |
| Documents can contain text that looks like citations. | Assign labels from the chunks selected for the prompt. | Label checks cannot prove that the source supports the claim. |
| An answer can mix valid and unknown references. | Discard the entire answer on a citation error. | The user also loses any correct parts. |
| A model could request a larger search or a looser cutoff. | Allow only the query in tool arguments. | Changing retrieval settings requires application support. |
| Multiple searches may return overlapping evidence. | Preserve prior source labels and send only new context. | The model can miss evidence that exceeds the remaining budget. |
| A model can propose an unintended action. | Store a preview and require explicit user confirmation. | The client must handle expiry and cancellation. |
| A client may retry after losing a response. | Tie one ticket to each action ID and commit both writes together. | A new action ID counts as a separate request. |
| A new model may lack a tokenizer mapping. | Configure the context encoding independently from the generation model. | Local token estimates may differ from actual API usage. |
| Live model calls introduce cost and variability into CI. | Use substitute providers for automated tests and run live smoke tests separately. | API compatibility and answer quality require additional checks. |

## Next

- [ ] Build a labeled question set covering expected sources, abstention and ticket requests.
- [ ] Compare retrieval thresholds and report Recall@K, MRR, groundedness and abstention accuracy on held-out cases.
- [ ] Measure generation latency, token usage and local token estimation accuracy.
- [ ] Package the API with Docker and add structured logs that omit secrets.
- [ ] Publish a hosted demo with fictional data and examples of answers and abstentions.
