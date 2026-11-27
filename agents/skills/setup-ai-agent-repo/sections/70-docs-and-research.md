## Docs and research

Knowledge that outlives the task goes in the repo, not the transcript.

- **Research**: one file per topic under [docs/research/](docs/research/), with
  the sources (URLs) and the date they were gathered. Never leave findings only
  in the conversation.
- **Offline copies**: when a doc links an external page, cache a text snapshot
  under [docs/offline/](docs/offline/) with a `Source`/`Retrieved` header, and
  link the live page and the snapshot next to each other.
- **Decisions**: record one in [docs/adr/](docs/adr/) when the reasoning will
  not be obvious from the code, and keep it current when the decision changes.
- **Vocabulary**: [CONTEXT.md](CONTEXT.md) pins the domain terms so code,
  commits and docs use the same words.
- **Links**: reference markdown files as clickable relative links
  (`[plan](docs/plan.md)`), never as bare paths in backticks. Resolve the path
  relative to the file you are editing.
- Commit docs with the change they describe, and update the plan when a
  decision changes rather than leaving a stale plan behind.
