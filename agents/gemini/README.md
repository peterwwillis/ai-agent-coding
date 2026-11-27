# gemini/

`GEMINI.md` in this directory predates the fragment model: it is a collection of
Gemini CLI memories plus the git/PR workflow that agent was given (worktree per
change, never merge a PR, draft-PR then ready-for-review, poll CI, `gw` for
worktrees, `gh` command crib sheet).

It is kept as-is because it is the only written record of those rules, and it
shows a real problem the rest of this directory exists to fix: **the three
agents have drifted apart.** Pi's global file says nothing about worktrees; the
Gemini file requires them; the Claude setup has neither. Claude Code reads
`CLAUDE.md`, Gemini reads `GEMINI.md`, Pi reads both — so each agent currently
gets a different rulebook.

The fix is the chunk model in [`../global/`](../global/README.md): rules that
should hold for every agent become fragments, get synced into the canonical
`~/.agents/AGENTS.md`, and every agent gets a shim
([`../targets.tsv`](../targets.tsv)). Rules that are genuinely
agent-specific — tool names like `gw`/`gh`, a worktree convention only one
agent follows reliably — stay in the per-agent file and are noted here.

Migration is a content decision, not a file move: when a rule from this file is
adopted globally, add the fragment, sync, then trim the copy here to a pointer.
Never keep two copies of the same rule — the drift is what this directory is
trying to end.
