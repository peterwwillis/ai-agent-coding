# pi/

Pi-specific notes. Pi is the daily driver, so it gets first-class treatment —
but nothing in `global/` or `skills/` depends on it.

## What Pi reads

| Thing | Location | Managed by this repo? |
| --- | --- | --- |
| Global instructions | `~/.pi/agent/AGENTS.md` (also accepts `CLAUDE.md`) | Yes — chunks synced from [`../global/`](../global/README.md) |
| Skills | `~/.pi/agent/skills` (symlink to `~/.agents/skills`) | Yes — authored skills linked, upstream from the manifest |
| Settings | `~/.pi/agent/settings.json` | **No** — yours |
| MCP servers | `~/.pi/agent/mcp.json` | **No** — yours |
| Extensions/packages | `~/.pi/agent/settings.json` `packages[]` + `extensions/` | **No** — yours |
| Credentials | `~/.pi/agent/auth.json`, `provider-keys.json` | Never — not in git, ever |
| Sessions, state | `~/.pi/agent/sessions`, `~/.pi/piagent-state` | No |

Pi is installed with mise (`pi = "latest"` in
`env/local/<os>/<host>/user/mise-agents/Makefile.inc`), alongside
`claude-code`, `opencode` and the other CLIs.

## Why settings are not managed here

Pi rewrites `settings.json` itself — changelog versions, enabled-model lists,
per-extension version pins — and the two machines (thinkpad, macdaddy) differ.
Templating or merging it would mean fighting the tool and guessing at
machine-local state. The package list is worth *reading* (it is the best
inventory of the extensions in use), but it is not an install target.

## Optional helper: one deliberate settings edit

If a documented change is easy to get wrong by hand (nesting, array append,
type coercion), use the narrow helper instead of editing blind:

```sh
bin/pi-setting-set.sh defaultThinkingLevel high        # string value
bin/pi-setting-set.sh packages += npm:pi-subagents     # append to an array
```

It validates the key path, backs up `settings.json`, writes atomically, and
does nothing else. It is **not** part of `agents-install.sh` and is not
expected to be run on every machine — most changes are still hand edits.

## Packages in use (inventory, not a target)

`pi-subagents`, `pi-background-tasks`, `pi-loop-police`, `pi-mcp-adapter`,
`pi-web-access`, `pi-permission-system`, `pi-redact-all`, `pi-quotas`,
`pi-spiral`, `@nehlis/pi-effort`, `@d3ara1n/pi-access-denied`, `cc-safety-net`,
plus provider packages. Check `settings.json` for the current list; it changes.
