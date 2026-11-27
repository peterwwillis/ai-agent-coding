# agents/ — machine setup for AI agent coding

Source of truth for the **agent-facing** half of a machine: the global
instruction file every agent reads, the skills that get installed, the
per-agent shims that make one set of rules work in Pi, Claude Code, OpenCode
and Gemini CLI, and the installers that put them in place.

The other half — standing up repos — is a skill, not a directory:
[setup-ai-agent-repo](./skills/setup-ai-agent-repo/SKILL.md) plus the
templates it writes from
([skills/setup-ai-agent-repo/templates/](./skills/setup-ai-agent-repo/templates/)).

Everything here is deliberately **agent-agnostic**: one canonical instruction
file, one skills directory, thin per-agent shims. Pi is first-class because it
is the daily driver, not because the layout is Pi-specific.

## Layout

| Path | What it is | Lands on the machine at |
| --- | --- | --- |
| [`global/`](./global/README.md) | Ordered global AGENTS.md rule fragments | `~/.agents/AGENTS.md` (managed chunks) |
| [`skills/manifest.txt`](./skills/manifest.txt) | Pinned third-party skills (`source@skill`) | `~/.agents/skills/` via `npx skills` |
| [`skills/<name>/`](./skills/README.md) | Skills authored here | `~/.agents/skills/<name>` (per-skill symlink) |
| [`targets.tsv`](./targets.tsv) | Agent → instruction-file → skills-dir map | consumed by `bin/agents-shims.sh` |
| [`pi/`](./pi/README.md) | Pi-specific notes and optional helpers | — |
| [`claude/`](./claude/README.md) | Claude Code notes | — |
| [`gemini/`](./gemini/README.md) | The older Gemini rule file, kept as the drift example | — |
| [`skills/setup-ai-agent-repo/`](./skills/setup-ai-agent-repo/SKILL.md) | Skill + templates that scaffold a repo | target repo |

## Install

```sh
bin/agents-install.sh            # everything below, idempotent
bin/agents-install.sh --check    # report drift, change nothing
```

What it does, in order:

1. `bin/agents-md-sync.sh --apply` — writes the managed chunks of
   [`global/*.md`](./global/README.md) into the live instruction file.
2. `bin/agents-skills-install.sh` — installs third-party skills from the
   pinned manifest with `npx skills`.
3. `bin/agents-skills-link.sh` — symlinks authored skills into
   `~/.agents/skills/`.
4. `bin/agents-shims.sh` — creates missing per-agent shims from
   [`targets.tsv`](./targets.tsv).

Each step is independently runnable; the wrapper only sequences them.

## What is managed, and what is not

**Managed, chunk by chunk.** The global instruction file is editable by hand.
Only the sections wrapped in `<!-- BEGIN AGENTS-SYNC:<fragment> -->` /
`<!-- END AGENTS-SYNC:<fragment> -->` are rewritten by the sync script.
Anything you add between or after the chunks survives every update. This is
the same idea as the dingles block already used in project `AGENTS.md` files.

**Not managed: agent settings.** `~/.pi/agent/settings.json`,
`~/.claude/settings.json`, credentials and provider files belong to the
machine owner. This repo does not template, mirror or merge them. Where a
documented change is easy to get wrong by hand, a narrow helper exists (see
[`pi/README.md`](./pi/README.md)) — it applies one explicit change and is not
part of any install flow.

**Skills, two ways.** Skills maintained upstream are installed from a pinned
manifest so upstream stays the owner of the content and `npx skills update`
still works. Skills authored here are symlinked per skill, so editing the live
copy edits the repo and git history follows along.

## Per-agent instruction files (verified)

| Agent | Instruction file | Source |
| --- | --- | --- |
| Pi | `~/.pi/agent/AGENTS.md` (also reads `CLAUDE.md`) | pi `docs/configuration.md#context-files` |
| Claude Code | `~/.claude/CLAUDE.md` | code.claude.com/docs/en/claude-directory |
| OpenCode | `~/.config/opencode/AGENTS.md` | opencode.ai/docs/instructions |
| Gemini CLI | `~/.gemini/GEMINI.md` | google-gemini.github.io/gemini-cli/docs/cli/gemini-md.html |

If an agent is missing from this table, its path has not been verified yet —
check its docs and add a row to [`targets.tsv`](./targets.tsv) rather than
guessing. Shims are only created when the target file does not already exist;
an existing real file is reported, never overwritten.

## Adding things

| I want to… | Do this |
| --- | --- |
| Change a global rule | Edit the fragment in `global/`, run `bin/agents-md-sync.sh --apply` |
| Add a rule that must not be synced | Write it in the live file, outside any managed chunk |
| Add an authored skill | `mkdir agents/skills/<name>`, write `SKILL.md`, run `bin/agents-skills-link.sh` |
| Add an upstream skill | Add a pinned line to `skills/manifest.txt`, run `bin/agents-skills-install.sh` |
| Support a new agent | Add a row to `targets.tsv`, run `bin/agents-shims.sh`, update the table above |
| Configure a repo | Use the [`setup-ai-agent-repo`](./skills/setup-ai-agent-repo/SKILL.md) skill |

## Recovering a machine from scratch

```sh
git clone <this repo> && cd ai-agent-coding/main
make -C env/local/linux/thinkpad/user/ai-agents install   # tools via mise, then bin/agents-install.sh
```

Then install the agents themselves (`pi`, `claude-code`, …) via mise — the
list lives in `env/local/<os>/<host>/user/mise-agents/Makefile.inc` — and
authenticate each one. Nothing secret is stored in this repo.
