---
name: alltrails-trail-data
description: Extract trailhead coordinates, parking info, and alert text from AllTrails trail pages using hardened, DataDome-safe agent-browser scripts. Use when researching AllTrails trails — coords, directions links, alerts — or when an existing cached AllTrails dataset needs extending or refreshing.
author: ai-skills@peter.mutable.cc
---

AllTrails runs DataDome bot protection. **NEVER batch-navigate alltrails.com** — rapid loops lock the agent-browser profile for a long time (incident: 2026-10-04). Everything in this skill exists because of that incident.

## CACHE FIRST — check before fetching anything

Trailhead coordinates, parking, fees, and alert text for every already-cached trail are ALREADY SAVED. Check these before any fetch:

- `<repo>/docs/research/trail-access.md` — coords for all cached trails, parking/fees, alerts.
- `~/.cache/tmp/at_details.jsonl` — per-trail JSONL: Google Maps directions links (trailhead coords) + alert text.
- `~/.cache/tmp/at_details_final.json` — merged per-slug map of the same, plus alerts recaptured via the alerts pass.

Only fetch trails missing from these caches.

## Scripts (in this skill's scripts/ dir)

All require the **logged-in agent-browser session** (headed Chrome, persistent profile, stealth init-script — see the `agent-browser` skill). List-file lines: `"<slug> <url>"`.

| Script | What it does | Pacing |
|---|---|---|
| `snap-at.sh <list>` | Slow page-text capture → `docs/offline/<slug>.md`; block pages cool down 90 s, automatic retry pass at the end | 12 s between pages |
| `snap-at-human.sh <list>` | Human-like pass: real CDP clicks/scrolls only, jittered 35–70 s dwell, scroll-reading, coffee breaks; extracts coords + alerts | `AT_GAP=40 AT_JITTER=30` |
| `snap-at-details.sh <list>` | Faster pass for coords + alerts using eval'd clicks (less safe; prefer snap-at-human) | `AT_GAP=45` |
| `snap-at-alerts.sh <list>` | Re-capture alert text only (snapshot `@ref` clicks on the "N alerts" chip, "more" expanded), merges into `at_details_final.json` | `AT_GAP=30` |

Preference order for fresh fetches: `snap-at-human.sh` (safest) → `snap-at-details.sh` → never hand-rolled browser loops.

## Stop-on-block protocol (all scripts)

Before touching each page the scripts probe for DataDome challenge markers (captcha-delivery scripts, `alltrails.com` title, "verification required / temporarily restricted / unusual activity" text, tiny body). On ANY block the run:

- exits immediately with code 3,
- writes the unprocessed remainder to `~/.cache/tmp/at_det_resume.txt` (or `at_alerts_resume.txt`).

Resume later by feeding the resume file back as the list-file. **Never keep requesting through a block.** 3 consecutive load failures are treated as a block too.

## Data model

Each captured trail becomes a JSONL line:

```json
{"slug":"...","url":"...","coords":{"coords":"https://maps/dir/..."},"hasAlert":{"n":"2 alerts"},"alerts":["..."]}
```

Alert text has newlines collapsed to `" | "`. Merging into `at_details_final.json` is done by the alerts script.

## Other bot-protected sites

booking.com and similar sites tolerated a handful of quick navigations but should be treated with the same pacing discipline — see the `bot-protected-fetching` skill.
