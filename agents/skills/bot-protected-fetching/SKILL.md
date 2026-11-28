---
name: bot-protected-fetching
description: Fetch pages from bot-protected sites (DataDome, CAPTCHA walls, aggressive rate limiting) safely — one page at a time with generous jittered delays, block detection, and stop-on-block with a resume file. Use when a site blocks curl or returns challenge pages, when snapshotting protected content, or when an automated fetch loop keeps getting blocked.
author: ai-skills@peter.mutable.cc
---

Bot-protected sites punish automation with escalating blocks that can lock a browser profile for a long time. The rules below come from a real incident (2026-10-04: rapid page loops triggered DataDome and locked the session).

## Core rules (non-negotiable)

1. **NEVER batch-navigate or loop fast.** One page at a time, generous delays between pages (tens of seconds, jittered — never a fixed tight interval).
2. **Check existing caches first.** Before fetching anything, check whether the data is already saved (repo docs, previous JSONL/detail dumps). Only fetch what is genuinely missing.
3. **Stop-on-block.** The moment any block/captcha/challenge marker is seen, STOP the run immediately. Write the unprocessed remainder to a resume file. Never keep requesting through a block, never "push through" with retries.
4. **Treat load failures as blocks.** 3 consecutive tiny/empty page loads is a soft block — stop the same way.
5. **Same discipline everywhere.** A site that tolerated a few quick requests once is not evidence it will tolerate it again. Apply the pacing to any bot-protected site.

## Browser setup

Use the `agent-browser` skill's launch recipe: headed Chrome, persistent profile (`~/.cache/agent-browser-profile`), stealth init-script. Log into the site once in the visible window; later runs reuse the authenticated session. curl does **not** work on DataDome-protected sites — don't try.

## Template script

`scripts/paced-capture.sh` in this skill is a proven template (adapted from a hardened AllTrails capture pass). Configure via env vars:

```bash
BLOCK_RE='access denied|are you a robot|unusual activity|datadome' \
OUT_DIR=./docs/offline GAP=15 COOLDOWN=90 \
  bash <this-skill-dir>/scripts/paced-capture.sh list.txt
```

- List-file lines: `"<slug> <url>"`.
- Writes `<OUT_DIR>/<slug>.md` with the standard offline-snapshot header (Source + Retrieved).
- Block-marked page → cool-down (default 90 s), page queued for the retry pass that runs automatically at the end.
- Tiny page (<400 bytes) → one re-check after 30 s, else queued for retry.
- Adapt `BLOCK_RE` (and any per-site checks in the loop) to the target site's challenge markers before running.

## Human-pass hardening (when pacing alone isn't enough)

For the most aggressive protection, make the session look like a reading human:

- **All interactions use real CDP input events** (`agent-browser click/scroll/press` on snapshot `@ref`s) — never JS `eval`'d `.click()`; untrusted `isTrusted:false` events are a bot signal.
- `eval` only for **passive DOM reads** (hrefs, innerText) — no synthetic events.
- Jittered dwell between pages (35–70 s), a couple of wheel scrolls with pauses while "reading", occasional scroll-back-up, longer coffee breaks every 8–12 pages.
- Re-check block markers after any interaction (opening a modal, clicking).

See the `alltrails-trail-data` skill for a full concrete implementation of this pattern.
