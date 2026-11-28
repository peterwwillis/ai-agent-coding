# Agent instructions — <REPO_NAME>

<What this repository is, what it is not, and the single most important rule
for working in it. An agent that reads only this paragraph should still not
break anything.>

## Quick reference

```sh
<make check>            # the gate: tests + lint, must pass before commit
<make test>             # tests only
<make run>              # run it locally (<URL or port>)
```

- Architecture: <[DESIGN.md](DESIGN.md) — one line on the shape of the system>.
- Entry points: <`path/to/main`>, <`path/to/api`>.
- Where knowledge lives: <[docs/research/](docs/research/)>, <[docs/adr/](docs/adr/)>.

<!-- Paste the sections from the skill's sections/ directory that apply, then
delete this comment and any section you did not use:

  15-worktrees.md  20-issue-tracking-*.md  30-quality-gate.md
  40-commit-discipline.md  50-learnings.md  60-verification.md
  70-docs-and-research.md  75-memory.md  80-skills.md  85-pull-requests.md
  90-safety.md
-->
