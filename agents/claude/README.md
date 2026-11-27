# claude/

Claude Code wiring. Same rules, different filename.

## Shims

Claude Code reads `~/.claude/CLAUDE.md` (user memory) and `./CLAUDE.md` in a
project. Pi reads both `AGENTS.md` and `CLAUDE.md`. So the canonical content
lives once, in `~/.agents/AGENTS.md`, and each agent gets a shim:

| Target | Kind |
| --- | --- |
| `~/.pi/agent/AGENTS.md` | symlink |
| `~/.claude/CLAUDE.md` | symlink |
| `~/.config/opencode/AGENTS.md` | symlink |
| `~/.gemini/GEMINI.md` | symlink |

`bin/agents-shims.sh` creates a shim only when the path is missing. If a real
file is already there, it says so and leaves it alone — an existing file may
hold machine history that a symlink would bury.

## In a project

Do not duplicate the rules. Project-level `CLAUDE.md` is a one-line pointer, so
Claude lands on the repo's real instructions:

```markdown
IMPORTANT: Review [AGENTS.md](AGENTS.md) before beginning any work.
```

That is the whole file. `setup-ai-agent-repo` writes it that way.

## Skills

Skills installed by `npx skills` land in `~/.claude/skills` as well as the
canonical `~/.agents/skills`; `~/.claude/skills` may contain copies rather than
symlinks. Treat `~/.agents/skills` as the source of truth when editing, and
re-run `bin/agents-skills-install.sh` / `bin/agents-skills-link.sh` rather than
patching a copy.

## Safety settings

`~/.claude/settings.json` (hooks, permissions, allow/deny lists) is machine
state: not templated here. If you want the git guardrails Claude-side, the
`git-guardrails-claude-code` skill installs hooks — run it per machine; the
result is a settings file diff, not a repo file.
