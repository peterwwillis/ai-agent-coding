# global/ — global rule fragments

The always-loaded instruction file every agent reads is **generated and
updated from these fragments**, one file per topic, in filename order.

| Fragment | Covers |
| --- | --- |
| `00-*.md` | Header and how the file is maintained |
| `10-*.md` | Autonomy and consent rules (when to stop, when to ask, what never to post) |
| `20-*.md` | Tool usage (question tool, codemode, web research, file authoring) |
| `30-*.md` | Filesystem and privilege rules (`~/.cache/tmp` instead of `/tmp`, `pkexec` instead of `sudo`) |
| `40-*.md` | Network truths (DoH while VPN, bot-blocked fetches) |
| `50-*.md` | Git and commit discipline |
| `60-*.md` | Host notes for machines this repo provisions |

Order matters: fragments are concatenated in `sort` order, so keep the numeric
prefix and add new topics in the gap (e.g. `25-…`) rather than renumbering.

## Chunk model

Each fragment is written into the live file inside a pair of markers:

```markdown
<!-- BEGIN AGENTS-SYNC:20-tool-usage -->
…fragment content…
<!-- END AGENTS-SYNC:20-tool-usage -->
```

The sync script replaces only what is between the markers:

```sh
bin/agents-md-sync.sh            # check: show what would change, non-zero if drift
bin/agents-md-sync.sh --apply    # rewrite the managed chunks in place
bin/agents-md-sync.sh --prune    # also delete chunks whose fragment is gone
```

Consequences worth knowing:

- **Hand edits outside the markers are permanent.** Add machine-specific notes
  at the end of the file, or between chunks, and updates leave them alone.
- **Hand edits inside a marker are lost on the next `--apply`.** If a hand
  edit is worth keeping, move it into the fragment that owns the chunk.
- A fragment with no marker yet is **appended** at the end of the file, wrapped
  in fresh markers. It is never inserted into the middle automatically.
- `--apply` backs up the live file to `<file>.bak-<timestamp>` before writing.

## First run on a machine

The live file is `~/.agents/AGENTS.md` (`AGENTS_MD_FILE` overrides it). On a
machine that already has global rules somewhere else — `~/.pi/agent/AGENTS.md`
is the usual case — pick one migration:

```sh
# The old file's content already lives in these fragments: start clean and
# keep the old file around as the backup.
bin/agents-md-sync.sh --seed-empty --apply
cp -p ~/.pi/agent/AGENTS.md ~/.pi/agent/AGENTS.md.pre-sync

# The old file has hand-written rules that are NOT in any fragment: copy it
# in, then move each rule into a fragment and run --apply again.
bin/agents-md-sync.sh --seed-from ~/.pi/agent/AGENTS.md --apply
```

`bin/agents-shims.sh` then points each agent's instruction file at the
canonical one, so there is a single file to edit and a single file to sync.

## What belongs here

Only rules that must apply in **every** session, in **every** repo: consent and
safety policy, tool-usage corrections, environment traps that are true
machine-wide, commit discipline. Anything that only applies to one kind of task
belongs in a skill; anything that only applies to one repo belongs in that
repo's `AGENTS.md` (see the
[setup-ai-agent-repo](../skills/setup-ai-agent-repo/SKILL.md) skill).
