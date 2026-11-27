## Issue tracking

This project uses **dingles** for issue tracking. Read
[.dingles/README.md](.dingles/README.md) for the full workflow.

**Do NOT use markdown TODO lists, task lists, or external trackers.**

**Never read, grep or parse the `.dingles/` store directly** — enumerate and
search only through the CLI (`dingles list`, `dingles ready`, `dingles show`).
The store's file layout is an implementation detail and hand-editing it
corrupts state.

- Find work: `dingles ready` (unblocked) or `dingles list`.
- Start work: `dingles claim <id>` — it moves the issue to `in_progress`.
- Record progress: `dingles update --comment <id> "…"`.
- Finish: `dingles close --commit --reason "…" <id>`.
- Everything else is `dingles update` (priority, assignee); reopening is
  `dingles open <id>`.
- Link discovered work with `--depends-on`, and file a ticket when you find a
  problem you are not fixing now.

The issue working copy is a cache: `.dingles/issues/` and `.dingles/state.json`
mirror the storage branch and must never be committed. If they show up in
`git status`, `dingles doctor --fix` repairs the ignore entries.
