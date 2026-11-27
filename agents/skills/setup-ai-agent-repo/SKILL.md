---
name: setup-ai-agent-repo
description: Set up a repository so AI coding agents work in it reliably — one AGENTS.md that Pi, Claude Code, OpenCode and Gemini all read, the repo skill convention, issue tracking, a declared quality gate, commit discipline, a research/docs layout, safety rules, and a checker that verifies the result. Use when starting a new repo, when an existing repo has no AGENTS.md, when agents keep making the same mistake, or when asked to "set up this repo for AI coding".
---

# Set up a repo for AI agent coding

One-time bootstrap of the **agent-facing contract** for a repository: what an
agent must know before touching the code, what counts as done, and where
knowledge goes so the next session starts smarter than this one.

This skill is agent-agnostic. Pi, Claude Code, OpenCode, Gemini CLI and
anything else that reads `AGENTS.md` and `.agents/skills/` get the same rules.
No agent-specific instruction file is ever the source of truth.

## What gets written

| Artifact | Why it exists | Governed by |
| --- | --- | --- |
| `AGENTS.md` | The contract: orientation, commands, quality gate, commit rules, hard-won traps | this skill, `writing-for-agents`, `context-engineering` |
| `CLAUDE.md` | One-line pointer so Claude Code lands on `AGENTS.md` | this skill |
| `.agents/skills/` | Repo-local procedures (repeatable tasks, not one-off instructions) | `writing-for-agents` |
| `docs/agents/issue-tracker.md` | Tracker facts that `to-tickets` / `triage` / `to-spec` read | `setup-matt-pocock-skills`, `to-tickets` |
| `Makefile` `check` target | One command that means "green" | `build-test-release`, `constraint-driven-development` |
| `CONSTRAINTS.md` | The written quality bar, so agents cannot quietly lower it | `constraint-driven-development` |
| `.gitignore` block | Keeps agent state out of commits | this skill |
| `docs/research/`, `docs/offline/`, `docs/adr/` | Where findings and decisions survive | `research-docs-workflow`, `offline-web-snapshots`, `documentation-and-adrs` |
| `CONTEXT.md` | Shared vocabulary for the domain | `domain-modeling` |
| `.github/workflows/` (optional) | The same `check` on every push | `ci-cd-and-automation` |

Order matters: orientation before rules, rules before procedures, procedures
before CI. Each phase is verifiable on its own.

## Phase 0 — Detect (read, do not assume)

Run these and read the output. Never propose a layout before knowing what is
already there.

```sh
git remote -v                                   # hosting: github / codeberg / none
git log --oneline -15                           # commit style actually in use
ls -a                                           # existing AGENTS.md/CLAUDE.md/.dingles/.agents/CI
find . -maxdepth 2 -name 'AGENTS.md' -o -name 'CLAUDE.md' -o -name 'CONTEXT.md'
test -f Makefile && sed -n '1,40p' Makefile     # is there a check/test/run target?
test -f package.json && jq -r '.scripts' package.json
test -f pyproject.toml && sed -n '1,40p' pyproject.toml
test -f .pre-commit-config.yaml && echo pre-commit present
ls .github/workflows .woodpecker.yml 2>/dev/null
git ls-files | head -50                         # what kind of repo is this, really?
```

Record, in your own words: language(s) and layout, the command that runs the
tests, whether a `check` target already exists, which agents have files here,
and whether issue tracking exists (`.dingles/`, `.scratch/`, GitHub issues).

**Stop conditions:**

- `git rev-parse --is-inside-work-tree` fails → this is not a repo; ask before
  creating one (`git init` and a first commit are the user's call).
- An `AGENTS.md` already exists → do not overwrite it. Phase 2 becomes a merge:
  add missing sections, leave hand-written guidance intact, then verify.
- The repo is a fork/vendored upstream → agent files usually belong in a
  private overlay, not in the fork. Ask.
- The repo is an upstream you *contribute* to (not own) → read its
  `CONTRIBUTING.md` and existing `AGENTS.md` first. Many projects forbid
  automated commits, PRs and comments outright; the section you write then is
  a contribution policy, not a quality gate. Never add your own workflow rules
  to someone else's repo.

## Phase 1 — Interview (four questions, batched)

Ask **once**, in a single questionnaire (`ask_user_question_zenity`, or the
`ask_user_question` tool). Skip any question Phase 0 already answered, and lead
with the recommended option.

1. **Issue tracker** — `dingles` (local, this ecosystem), GitHub Issues
   (`gh`), local markdown under `.scratch/`, or none. Wiring a tracker is what
   makes `to-tickets`, `triage` and `to-spec` usable, and what replaces
   markdown TODO lists.
2. **Quality gate** — the exact command that means "green". If the repo has
   one, use it verbatim. If not, propose `make check` and fill it with the
   real test/lint commands. Never invent a gate that does not run.
3. **Docs depth** — `full` (`docs/research/` + `docs/offline/` + `docs/adr/` +
   `CONTEXT.md`), `light` (`docs/` + `CONTEXT.md`), or `none`.
4. **Safety posture** — `default` (no `/tmp`, no `sudo`, commit rules),
   `strict` (also: no network writes, no destructive git, ask before
   privileged steps), or `minimal` (commit rules only).

If the user declines the questionnaire, take the recommended answer for each
and say which defaults you applied.

## Phase 2 — Write

Copy from this skill's `templates/` and `sections/`; fill placeholders `<LIKE_THIS>`;
delete anything that is not true for this repo. Write only what the repo can
actually do — a command that does not run is worse than no command.

### 10. `AGENTS.md` — the contract

Start from [templates/AGENTS.md](templates/AGENTS.md). Its sections come from
[sections/](sections/), each one earned in a real repo:

| Section | Include when | Source of the pattern |
| --- | --- | --- |
| Orientation + quick reference | always | repos that put build/test/run at the top get fewer wrong commands |
| Issue tracking | a tracker is configured | the dingles block, byte-identical across repos |
| Quality gate | always | "pre-commit must pass before push" is the rule that survives |
| Commit discipline | always | commit-in-session, explicit staging, append-only history |
| Learnings (hard-won) | after the first real bug | the highest-value section in every mature repo |
| Verification ritual | the repo has a UI, or claims are hard to trust | eyeball the screenshots; assertions are a floor, not proof |
| Docs and research | when knowledge outlives the task | research committed, sources dated, links clickable |
| Skills | the repo has any `.agents/skills/` | procedures belong in skills, not in AGENTS.md |
| Safety | always | no `/tmp`, no `sudo`, no unapproved internet writes |
| Worktrees | the repo is shared, or `main` must stay clean | worktree-per-change, no edits in `main` |
| Knowledge base | the repo accumulates durable research | memory files with indexes, searched on demand |
| Pull requests | the repo takes PRs, or it is an upstream you contribute to | draft-then-ready, never merge, never write PR prose |

Rules for this file:

- **Under ~150 lines.** If it grows past that, move the depth into
  `docs/agents/<topic>.md` and link it. A 400-line instruction file gets
  skimmed, not followed.
- **Commands must be copy-pasteable and real.** Include the expected output or
  exit condition for anything non-obvious.
- **No TODO lists.** Work items go in the tracker.
- **No restating of skills.** If a procedure exists as a skill, name it.
- **No secrets, no host-specific paths** that only work on one machine; put
  those in the machine docs and link them.

### 15. Worktrees (optional)

If `main` must stay clean (shared repo, deploy branch, or the user works in
worktrees already), add [sections/15-worktrees.md](sections/15-worktrees.md).
Do not add it to a solo repo: a mandatory worktree in a one-person repo is
ceremony that agents will half-follow.

### 20. `CLAUDE.md` — pointer, not a copy

[templates/CLAUDE.md](templates/CLAUDE.md): one line telling Claude to read
`AGENTS.md`. Two instruction files drift; one file plus a pointer cannot.

### 30. `.agents/skills/` — repo-local procedures

Create the directory only if the repo has repeatable procedures (release steps,
data refresh, provider onboarding). Copy [templates/skills-README.md](templates/skills-README.md)
and follow `writing-for-agents`: frontmatter
`name` + `description` that says *when* to use it, procedure over prose,
reference existing skills by name instead of restating them.

Do **not** copy the global skill set into the repo. Repo skills are for what is
true only here.

### 40. Issue tracking

If the user picked `dingles`:

```sh
dingles init --agents        # creates .dingles/ and the AGENTS.md integration block
```

If GitHub or local markdown: write `docs/agents/issue-tracker.md` from
[templates/agents-docs/issue-tracker.md](templates/agents-docs/issue-tracker.md)
so the upstream `to-tickets` / `triage` / `to-spec` skills know where issues
live, and add a short section to `AGENTS.md` saying the same thing in one line.

Whatever the tracker: add the store's working copies to `.gitignore`
(`.dingles/issues`, `.dingles/state.json`, `.scratch/`) — a tracker whose cache
is committed will conflict on every clone.

### 50. Quality gate and constraints

1. Ensure one command exists: `make check`, `npm run check`, `just check`,
   `task check`. Compose it from the real tools; do not implement checks.
2. Add a short `AGENTS.md` section: the command, what it runs, and the rule
   that a red tree is never committed.
3. If the user wants the bar written down (recommended for anything long-lived),
   run the `constraint-driven-development`
   interview and write `CONSTRAINTS.md`. Skip it for throwaway repos.
4. For a repo with commits or releases to automate, hand the pipeline to
   `build-test-release` rather than inventing
   one here.
5. Lockfiles are part of the gate: regenerate them with the tool version that
   wrote them (`poetry.lock`, `uv.lock`, `package-lock.json` all record it),
   then `--no-update`/normal install. A lockfile churned by a newer tool turns
   a one-line dependency change into a 500-line review.

### 60. Docs and research layout (per Phase 1 answer)

```sh
mkdir -p docs/research docs/offline docs/adr
```

- `docs/research/` — one file per topic, sources with retrieval dates
  (`research-docs-workflow`).
- `docs/offline/` — cached snapshots of pages the docs link
  (`offline-web-snapshots`).
- `docs/adr/` — decisions and their reasoning
  (`documentation-and-adrs`).
- `CONTEXT.md` — domain vocabulary
  (`domain-modeling`). Write it only when the repo
  has vocabulary worth pinning; an empty glossary is noise.

Add the "Docs and research" section to `AGENTS.md` so the agent writes findings
there instead of leaving them in a transcript.

### 75. Knowledge base (optional)

Only for a repo that accumulates research across many sessions: add
[sections/75-memory.md](sections/75-memory.md). For everything else, the
`docs/research/` layout in step 60 is the right amount of memory.

### 80. Pull requests (optional)

If the repo takes PRs — or is an upstream you contribute to — add
[sections/85-pull-requests.md](sections/85-pull-requests.md). It is the
section that prevents the two failure modes that get agents banned: merging
someone else's work, and writing PR/issue prose in the user's voice.

### 85. Safety

Add the "Safety" section from [sections/90-safety.md](sections/90-safety.md). It
covers the traps that have actually bitten: `/tmp` writes, `sudo` from a
non-interactive shell, unapproved internet posts, destructive git. For
agent-side guardrails (hooks that block `git reset --hard`, `push --force`,
`clean -fd`) run `git-guardrails-claude-code`
or configure the equivalent deny rules in the agent you use — and say clearly
in `AGENTS.md` that those hooks exist, because an agent that does not know a
hook exists will fight it.

For anything that accepts untrusted input, use
`security-and-hardening`; this skill only
sets the *working* rules, it does not audit code.

### 90. `.gitignore` block

Append [templates/gitignore.block](templates/gitignore.block). Agent state is
machine state: sessions, plans, local settings and tracker caches must never be
committed. Installed skills (`~/.agents/skills`) are global, not per-repo; a
repo should only commit *authored* skills.

### 95. CI (optional)

If the repo already has CI, make it run the same `make check`. If not, copy
[templates/workflow-ci.yml](templates/workflow-ci.yml) only when the user asks
for CI — an unused workflow is dead weight.

## Phase 3 — Verify (required)

Run the checker against the repo you just changed:

```sh
scripts/check-repo.sh <repo-path>          # from this skill's directory
scripts/check-repo.sh <repo-path> --strict # fail on warnings too
```

It checks the things that silently rot: `AGENTS.md` present and carrying the
required sections, `CLAUDE.md` pointing at it, skill frontmatter valid, the
declared gate existing and exiting, tracker store ignored, agent state ignored,
no markdown TODO lists when a tracker exists, relative markdown links resolving.

Fix every failure. Warnings are judgements: read them, then either fix the repo
or explain in `AGENTS.md` why the deviation is deliberate.

Then prove the gate is real:

```sh
make check   # or whatever the declared gate is — it must pass, now
```

## Phase 4 — Commit and report

Stage explicit paths (never `git add -A`), commit in the repo's existing style
(read `git log` for it), and report:

- the artifacts written and the one-line reason for each,
- the gate command and that it passed,
- checker output (pass/warn counts),
- anything you deliberately skipped and why,
- the first thing the user should do next (usually: open the tracker, or run
  `to-tickets` on the plan they have in mind).

## Re-running on a repo that already has agent files

Treat it as a migration:

1. Detect, then **diff against the templates** — report missing sections and
   contradictions, do not rewrite what is there.
2. Move duplicated procedures out of `AGENTS.md` into skills, referencing the
   skill from `AGENTS.md`.
3. If `CLAUDE.md` holds a full copy of the rules, replace it with the pointer
   and merge anything unique into `AGENTS.md`.
4. If the repo has no `check` target but a working test command, add the target
   first (smallest change), then continue.
5. Run Phase 3 before and after, so the improvement is visible.

## Anti-patterns this skill exists to prevent

- A `CLAUDE.md`, `GEMINI.md` and `AGENTS.md` with three different rule sets.
- Procedures living in `AGENTS.md` and never in a skill, so every repo
  re-derives them.
- A "quality gate" that no one has run since it was written.
- Markdown TODO lists next to a real tracker.
- Agent state (`sessions/`, `settings.json`, tracker caches) in git.
- A 400-line `AGENTS.md` that buries the two rules that matter.
- Learnings recorded as "be careful with Docker" instead of the error text,
  the cause, and the fix.
