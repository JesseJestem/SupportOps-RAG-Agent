# Now

The chat API retrieves documents, generates answers and checks citations.<br>
Work on tool calling has reached standalone knowledge search. The chat route still calls retrieval directly.<br>
Next, add continuous integration and measure retrieval and answer quality before connecting the agent.

## Milestones

Dates follow the tagged commits in Japan time.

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

## Next

- [ ] Run pytest, Ruff and mypy in GitHub Actions without live model calls.
- [ ] Build a labeled question set with expected sources and cases that require abstention.
- [ ] Compare retrieval thresholds and report Recall@K, MRR, groundedness and abstention accuracy on held-out cases.
- [ ] Connect search to a bounded agent loop and match each result to its call ID.
- [ ] Require explicit confirmation for mock tickets and prevent duplicate writes on retries.
- [ ] Package the API with Docker and add structured logs that omit secrets.
- [ ] Publish a hosted demo with fictional data and examples of answers and abstentions.