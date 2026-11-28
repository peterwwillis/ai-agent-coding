---
name: research-docs-workflow
description: Capture research findings as committed markdown in the repo — one file per topic under docs/research/, sources cited with retrieval dates, plan doc kept current, and all markdown cross-referenced with clickable relative links. Use when research results should be persisted to the repository, when writing or updating project docs, or when generating READMEs and index files.
author: ai-skills@peter.mutable.cc
---

Research that lives only in the conversation is lost. Anything learned from external sources (places, regulations, prices, trail intel, API facts) must land as committed markdown in the repo.

## Where things go

- **`docs/research/<topic>.md`** — one file per topic (e.g. `camping-spots.md`, `trail-access.md`). Every research file cites its sources (URLs) and notes when it was gathered.
- **`docs/plan.md`** — the living plan/summary of decisions; keep it updated as decisions are made.
- **`docs/offline/`** — offline snapshots of key linked pages (see the `offline-web-snapshots` skill).

## Workflow

1. Do the research (web search, fetch, browser).
2. Write the findings to `docs/research/<topic>.md` with per-claim source links and a "gathered <date>" note.
3. Cache key linked pages under `docs/offline/` and pair the links (below).
4. Update `docs/plan.md` if decisions changed.
5. Update the project's issue tracker with a progress comment when major findings land (tracker is project-configured — check the project's AGENTS.md).
6. Commit promptly: `git add docs/... && git commit -m "docs: ..."`.

## Offline link pairing

Every external site linked in the docs gets an offline snapshot, and the doc links BOTH the official site and the offline copy, next to each other, with paths relative to the referencing file's directory:

```markdown
[Guide Name](https://example.com/guide) · [offline](offline/guide.md)
```

Pages that can't be cached (JS-only shells, videos, paywalls) keep the live link only — note that in the doc if the source matters.

## Documentation style — clickable relative links

When writing or updating documentation and referencing a markdown file, ALWAYS use markdown hyperlink format — never a bare path in backticks or plain text. Use paths relative to the referencing file's directory (that's how GitHub/VS Code resolve links):

- from `docs/plan.md`: `[camping spots](research/camping-spots.md)`
- from `AGENTS.md`: `[plan](docs/plan.md)`, `[bear safety notes](docs/research/bears-safety.md)`

Link text should describe the target.

This applies to READMEs and indexes too: every markdown file mentioned in a README, index table, or directory listing MUST be a clickable markdown link (relative path) — not a bare filename, not a backtick path. Backticks are only for commands, code, and non-markdown file types. When generating index files programmatically, emit `[Title](file.md)` links, and re-generate rather than hand-patching if the format regresses.
