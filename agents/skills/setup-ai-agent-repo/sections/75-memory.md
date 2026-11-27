## Knowledge base

<Delete this section unless the repo accumulates durable research. The
`docs/research/` convention in the Docs section is enough for most repos; this
is for one that needs recall across hundreds of sessions.>

Memory is files in the repo, not chat history:

- `memories/SEMANTIC-INDEX.md` — topic -> file, one bullet each.
- `memories/PROCEDURAL-INDEX.md` — rules by trigger.
- `memories/OPEN-QUESTIONS.md` — unresolved contradictions and stale sources.
- Dated topic files (`memories/YYYY/MM/DD/semantic/<topic>.md`) carry YAML
  frontmatter with sources and `accessed_on` / `published_on` dates.

Rules: nothing is auto-loaded at session start — search the index for the
topics the task touches and read the linked files. Append corrections; never
rewrite the record. Run a dead-link check over the indexes before committing.
