# Agent instructions — <REPO_NAME>

<One paragraph: what this repository is, what it is not, and the single most
important rule for working in it. If an agent reads only this paragraph, it
should still not break anything.>

## Quick reference

<Copy-pasteable commands. Every line must actually run. State the expected
outcome where it is not obvious.>

```sh
<make check>            # the gate: full test + lint, must pass before commit
<make test>             # tests only
<make run>              # run it locally (<URL or port>
```

- Architecture: <[DESIGN.md](DESIGN.md) — one line on the shape of the system>.
- Entry points: <`path/to/main`>, <`path/to/api`>.
- Data/knowledge: <[docs/research/](docs/research/)>, <[docs/adr/](docs/adr/)>.

<!--
Paste in the sections from the skill's sections/ directory that apply, in this
order, then delete this comment and any section you did not use:

  15-worktrees.md                       (optional)
  20-issue-tracking-dingles.md          (or 20-issue-tracking-generic.md)
  30-quality-gate.md
  40-commit-discipline.md
  50-learnings.md
  60-verification.md
  70-docs-and-research.md
  75-memory.md                          (optional)
  80-skills.md
  85-pull-requests.md                   (optional)
  90-safety.md

Keep this file under ~150 lines. When a section needs more depth, put it in
docs/agents/<topic>.md and link it here.
-->
