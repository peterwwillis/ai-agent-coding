# skills/

Skills live here, one directory each, `SKILL.md` inside. `../link-skills.sh`
symlinks every one of them into `~/.agents/skills/<name>`.

| What | Where |
| --- | --- |
| Repo-setup skill (sections + templates it copies from) | `setup-ai-agent-repo/` |
| Authored/local skills | `agent-browser/`, `alltrails-trail-data/`, `bot-protected-fetching/`, `browser-use-xvfb/`, `build-test-release/`, `generate-code-docs/`, `offline-web-snapshots/`, `research-docs-workflow/` |
| Upstream skills: grouped catalog, overlaps, what to use for what | [third-party.md](third-party.md) |

The 65 upstream skills (mattpocock, addyosmani, vercel-labs) are **not** copied
here. They are installed in `~/.agents/skills`, they get updated upstream, and
[third-party.md](third-party.md) records which is which and when to reach for
one.

## Add a skill

```sh
mkdir -p <name>
$EDITOR <name>/SKILL.md
../link-skills.sh
```

`SKILL.md` starts with frontmatter — `name` matching the directory, and a
`description` that says when to use it:

```markdown
---
name: <name>
description: Use when <the situation>.
---
```

Procedures that are true only in one repository belong in that repository's
`.agents/skills/`, not here.
