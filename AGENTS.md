# Agent instructions — ai-agent-coding

This repository provisions machines and repositories for AI agent coding: the
`agents/` tree (global rules, skills, per-agent shims), the `svcs/` container
lab, `env/local/<os>/<host>/` host modules, and `bin/` scripts. Nothing here is
deployed to production; the risk is breaking a working machine setup, so
changes must be reversible and idempotent.

## Quick reference

```sh
make -C bin test                     # the gate: shell script tests + python tests
make -C bin test-agents              # agent-setup scripts only (no poetry needed)
make -C env/local/linux/thinkpad/user/ai-agents check    # machine state vs repo
bin/agents-md-sync.sh --check        # global instruction drift
```

- Machine setup: [agents/README.md](agents/README.md), design and evidence in
  [docs/agent-setup.md](docs/agent-setup.md).
- Repo scaffolding: the `setup-ai-agent-repo` skill in
  [agents/skills/setup-ai-agent-repo/SKILL.md](agents/skills/setup-ai-agent-repo/SKILL.md).
- Host modules are Makefile symlinks into `make/`; the real logic is in
  `make/*.Makefile` and `bin/*.sh`.

<!-- BEGIN DINGLES INTEGRATION -->

## Issue Tracking

This project uses **dingles** for issue tracking. Read [.dingles/README.md](.dingles/README.md) for full instructions.

**IMPORTANT**: Do NOT use markdown TODOs, task lists, or external issue trackers.

**NEVER read, grep, or parse the `.dingles/` store directly** — enumerate and
search only via the CLI (`dingles list` / `ready` / `show`). The store's file
layout is an implementation detail; hand-handling it corrupts state.

The issue working copy is a cache: `.dingles/issues/` and
`.dingles/state.json` are gitignored. If they appear in `git status`,
`dingles doctor --fix` repairs it.

<!-- END DINGLES INTEGRATION -->

## Quality gate

`make -C bin test` must pass before every commit. Shell scripts under `bin/`
and the skill's `scripts/` have tests in `bin/tests/`; a new script without a
test is unfinished. Fix the cause, never the assertion.

## Commits

- Commit finished work in the session that finished it; one commit per coherent
  change, staged by explicit path.
- Subject imperative, <= 72 chars, body says what and why, and `Refs: ding-…`
  for the ticket.
- History is append-only. Leave the tree clean, or name what is deliberately
  uncommitted.

## Learnings (hard-won)

- **Symlink targets are checked against the working directory.** Creating a
  host-module `Makefile` symlink with a repo-relative target is rejected by the
  permission system; `cd` into the module directory and create it there.
- **`~/.agents/skills` is the source of truth for skills.** Editing a copy in
  `~/.claude/skills` or a per-agent dir silently diverges; re-run
  `bin/agents-skills-link.sh` instead.
- **`npx skills` writes into every selected agent's skills dir**, so a failed
  install can leave several agents half-updated. Re-run the same pinned
  manifest rather than repairing by hand.
- **The chunk sync replaces anything between its markers.** A hand edit inside
  a managed chunk is lost on the next `--apply`; move it into a fragment.

## Safety

- Never write scratch files to `/tmp`; use `~/.cache/tmp/<random>`.
- No `sudo` from an agent shell; use one `pkexec` script or stop and ask.
- Do not post, publish or push anything outside this repo without explicit
  approval.
- Scripts here touch `$HOME` (`~/.agents`, `~/.pi/agent`, `~/.claude`). Anything
  that writes there must back up first, support `--check`, and never overwrite
  an existing real file without an explicit flag.
