# skills/

Two kinds of skills, deliberately handled differently.

## Authored here

Skills I write and iterate on (`setup-ai-agent-repo`, and whatever comes next).
They live at `agents/skills/<name>/SKILL.md` in this repo and are **symlinked
per skill** into `~/.agents/skills/<name>`:

```sh
bin/agents-skills-link.sh           # create missing links, report drift
bin/agents-skills-link.sh --check   # report only
```

Editing `~/.agents/skills/<name>/SKILL.md` edits the repo file, so git history
follows every improvement. Every agent that reads `~/.agents/skills` — Pi via
`~/.pi/agent/skills`, Claude Code via its own skills dir, anything `npx skills`
installed into — sees the same content.

Rules for an authored skill:

- `SKILL.md` frontmatter: `name` (matches the directory) and `description`
  written in third person, saying **when** to use it, not what it contains.
- **Reference existing skills by name instead of restating them.** If another
  skill already owns a topic (specs, tickets, tests, commits, review, docs), the
  new skill says "use `<skill>` at this step" and moves on.
- Keep the skill a procedure, not an essay: numbered phases, concrete file
  paths, commands that can be run.
- Anything longer than a screenful that the skill must *produce* belongs in
  [`setup-ai-agent-repo/templates/`](setup-ai-agent-repo/templates/) next to the skill that consumes it.

## Installed from upstream

Skills someone else maintains (mattpocock/skills, vercel-labs/skills, …) are
**not** copied into this repo. They are pinned in
[`manifest.txt`](./manifest.txt) as `source@skill` (one per line, comments with
`#`) and installed with `npx skills`:

```sh
bin/agents-skills-install.sh            # install missing entries
bin/agents-skills-install.sh --check    # compare manifest with .skill-lock.json
```

`npx skills` is agent-agnostic: it writes into each selected agent's skills
directory (`~/.claude/skills`, `~/.pi/agent/skills`, …) from the canonical
`~/.agents/skills` store, and records provenance in `~/.agents/.skill-lock.json`.
Pinning the manifest means the set is reproducible even though the content is
not ours.

## Finding new skills

Use the `find-skills` skill (`npx skills find <query>`), then add the winner to
`manifest.txt` with the source and skill name it printed.
