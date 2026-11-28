# Agent settings worth knowing

These files are machine state, not repo files. This directory does not manage
them — ask an AI agent to make the change, or edit them by hand.

| Agent | Settings | Instructions |
| --- | --- | --- |
| Pi | `~/.pi/agent/settings.json` | `~/.pi/agent/AGENTS.md` |
| Pi MCP servers | `~/.pi/agent/mcp.json` | — |
| Claude Code | `~/.claude/settings.json` | `~/.claude/CLAUDE.md` |
| OpenCode | `~/.config/opencode/` | `~/.config/opencode/AGENTS.md` |
| Gemini CLI | `~/.gemini/settings.json` | `~/.gemini/GEMINI.md` |

## Pi

Settings that are usually worth a look:

- `packages[]` — installed extensions/plugins (`pi install <pkg>` adds one).
- `defaultProvider`, `defaultModel`, `enabledModels` — model selection.
- `defaultTools` — tools loaded in every session (`+codemode`,
  `+tool_search`, `+ask_user_question`).
- `codemode.mode` — `on`/`off` for the JavaScript tool runner.
- `accessDenied` — paths agents may not touch, with the reason agents should
  read (`/tmp`, `/var/tmp`, `/dev/shm` are the usual entries).
- `extensions[]` — disable a built-in with a `-` prefix (`-builtin:mcp`).

`~/.pi/agent/auth.json` and `provider-keys.json` hold credentials. Never copy
them into a repo.

## Claude Code

- `permissions.allow` / `permissions.deny` — tool rules, e.g. deny
  `Bash(git push:*)`.
- `hooks` — commands run before/after tool use. A PreToolUse hook that rejects
  `git reset --hard`, `git clean -fd`, `git push --force` is the usual guard.
- `env` — environment variables for every session.

## Common to all agents

- One instruction file, symlinked (see `shims.sh`), so the rules cannot drift.
- Credentials and session state stay out of git; add them to `.gitignore` in
  any repo that might sit next to them.
