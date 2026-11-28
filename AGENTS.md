# Agent instructions — ai-agent-coding

This repository provisions machines and repositories for AI agent coding: the
`agents/` tree (global instructions, skills, per-agent symlinks), the `svcs/`
container lab, `env/local/<os>/<host>/` host modules, and `bin/` scripts.
Nothing is deployed to production; the risk is breaking a working machine
setup, so changes stay reversible.

## Quick reference

```sh
make -C bin test                      # python tests for bin/ scripts
cat agents/README.md                  # what a new machine/repo gets
cat agents/skills/setup-ai-agent-repo/SKILL.md   # how to set up a repo
```

- `agents/AGENTS.md` — global instructions; `agents/shims.sh` symlinks every
  agent's instruction file at it; `agents/link-skills.sh` links `agents/skills/`
  into `~/.agents/skills`.
- `agents/skills/setup-ai-agent-repo/` — skill, section blocks and templates
  for setting up a new repository.
- Host modules are Makefile symlinks into `make/`; the logic is in
  `make/*.Makefile` and `bin/*.sh`.

<!-- BEGIN DINGLES INTEGRATION -->

## Issue Tracking

This project uses **dingles** for issue tracking. Read [.dingles/README.md](.dingles/README.md) for full instructions.

**IMPORTANT**: Do NOT use markdown TODOs, task lists, or external issue trackers.

**NEVER read, grep, or parse the `.dingles/` store directly** — use the CLI
(`dingles list` / `ready` / `show`). The store layout is an implementation
detail; hand-handling it corrupts state.

The issue working copy is a cache: `.dingles/issues/` and `.dingles/state.json`
are gitignored. If they appear in `git status`, `dingles doctor --fix` repairs
it.

<!-- END DINGLES INTEGRATION -->

## Commits

One commit per coherent change, staged by explicit path. Subject imperative,
<= 72 chars; body says what and why, with `Refs: ding-…`. History is
append-only. Leave the tree clean or name what is deliberately uncommitted.

## Learnings (hard-won)

- **Symlink targets are checked against the working directory.** Creating a
  host-module `Makefile` symlink with a repo-relative target is rejected by the
  permission system; `cd` into the module directory and create it there.
- **`~/.agents/skills` is the source of truth for skills.** Editing a copy in a
  per-agent directory silently diverges.
- **Shell tests must run under `sh`.** Process substitution and `[[ ]]` work in
  bash and fail in `dash`; the scripts here are `#!/bin/sh`.

## Safety

- Never write scratch files to `/tmp`; use `~/.cache/tmp/<random>`.
- No `sudo` from an agent shell; use one `pkexec` script or stop and ask.
- Do not post, publish or push anything outside this repo without explicit
  approval.
- Scripts that touch `$HOME` must back up first and never delete.
