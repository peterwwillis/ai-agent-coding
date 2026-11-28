---
name: setup-ai-agent-repo
description: Set up a repository so AI coding agents work in it — AGENTS.md with real build/test commands, a quality gate, commit rules, learnings, safety rules, where issues are tracked, and where research and decisions go. Use when starting a new repo, when a repo has no AGENTS.md, or when agents keep making the same mistake in it.
---

# Set up a repo for AI agent coding

One file (`AGENTS.md`) plus a few conventions. Everything is plain markdown:
copy `templates/`, paste the `sections/` you need, fill in the placeholders.

## 1. Look at the repo first

```sh
git remote -v
git log --oneline -20          # commit style actually in use
ls -a                          # existing AGENTS.md, CLAUDE.md, .dingles, .agents, CI
sed -n '1,40p' Makefile        # existing test/run targets
jq -r .scripts package.json    # node projects
sed -n '1,30p' pyproject.toml  # python projects
```

Write down: language(s), the command that runs the tests, whether issues are
tracked, and which agents already have files here.

If an `AGENTS.md` already exists, **merge**: add what is missing, leave the
rest alone. Never overwrite it.

## 2. Ask four things

Ask once, in a single questionnaire:

1. **Issue tracker** — `dingles`, GitHub Issues (`gh`), local markdown
   (`.scratch/`), or none.
2. **Quality gate** — the exact command that means "green". Use the real one
   from the repo; if there is none, propose `make check` and fill it in.
3. **Docs** — full (`docs/research/`, `docs/offline/`, `docs/adr/`,
   `CONTEXT.md`), light (`docs/` + `CONTEXT.md`), or none.
4. **Safety** — `default` (no `/tmp`, no `sudo`, commit rules), `strict` (also
   no network writes, no destructive git), or `minimal`.

No questionnaire available? Take the recommended answer and say which defaults
you applied.

## 3. Write

Copy from `templates/`, paste from `sections/`, fill the `<PLACEHOLDERS>`.
Delete any section that is not true for this repo.

1. **`AGENTS.md`** — start from [templates/AGENTS.md](templates/AGENTS.md), then
   paste the sections from [sections/](sections/) that apply. Keep it under
   ~150 lines; if it grows, move depth into `docs/agents/<topic>.md` and link.
2. **`CLAUDE.md`** — [templates/CLAUDE.md](templates/CLAUDE.md), one line
   pointing at `AGENTS.md`. Never a second copy of the rules.
3. **`.gitignore`** — append [templates/gitignore.block](templates/gitignore.block).
4. **Tracker** — `dingles init --agents` for dingles. For GitHub or local
   markdown, write `docs/agents/issue-tracker.md` from
   [templates/agents-docs/issue-tracker.md](templates/agents-docs/issue-tracker.md)
   and add one line to `AGENTS.md` saying where work is tracked.
5. **Quality gate** — [templates/Makefile.check](templates/Makefile.check) adds
   a `check` target to the Makefile. Fill it with the real test/lint commands,
   then run it.
6. **Docs** — `mkdir -p docs/research docs/offline docs/adr` per the answer.
   `CONTEXT.md` only if the repo has vocabulary worth pinning.
7. **Skills** — `.agents/skills/<name>/SKILL.md` only for procedures that are
   true **only in this repo** (release steps, data refresh, migration order).
   [templates/skills-README.md](templates/skills-README.md) explains the format.
8. **CI (optional)** — [templates/workflow-ci.yml](templates/workflow-ci.yml)
   runs the same `check` command. Only add it if the user wants CI.

## 4. Check that it works

Run the gate command once — it must pass now. Run every command you wrote in
`AGENTS.md`; a command that does not work is worse than no command. If an
existing check does not pass, report it instead of writing a green-looking
file.

## 5. Commit

Stage explicit paths, commit in the repo's existing style, and report: what was
written, the gate command, anything deliberately skipped, and what to do next
(usually: file the first tickets).

## The sections

| Section | Use when |
| --- | --- |
| `15-worktrees.md` | `main` must stay clean / shared repo |
| `20-issue-tracking-dingles.md` | tracker is dingles |
| `20-issue-tracking-generic.md` | tracker is GitHub or local markdown |
| `30-quality-gate.md` | always |
| `40-commit-discipline.md` | always |
| `50-learnings.md` | always (it earns its place the first time a bug costs time) |
| `60-verification.md` | the repo has a UI, or assertions are easy to fool |
| `70-docs-and-research.md` | knowledge outlives the task (per answer 3) |
| `75-memory.md` | the repo accumulates research across many sessions |
| `80-skills.md` | the repo has any `.agents/skills/` |
| `85-pull-requests.md` | the repo takes PRs, or is an upstream you contribute to |
| `90-safety.md` | always |

## Rules for AGENTS.md

- Commands are copy-pasteable and real. Add the expected result when it is not
  obvious.
- No TODO lists — work goes in the tracker.
- No secrets, no paths that only work on one machine.
- Learnings are written as **symptom → cause → fix**, with the real error text.
- If it is a procedure, it belongs in a skill; `AGENTS.md` names the skill.

## Don't

- Keep three rule files for three agents; one `AGENTS.md` plus a pointer.
- Write a gate nobody runs.
- Leave findings only in the conversation.
- Commit agent state or tracker caches.
