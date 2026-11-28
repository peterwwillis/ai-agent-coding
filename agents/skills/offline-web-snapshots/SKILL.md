---
name: offline-web-snapshots
description: Fetch web pages and save offline text snapshots into the repo's docs/offline/ directory with a Source/Retrieved header. Use when caching a page for offline reference, snapshotting sources linked from docs, or batch-fetching research material so it stays readable without internet.
author: ai-skills@peter.mutable.cc
---

Save retrieved web material **locally in Git** so it can be read later with no internet. Raw page bytes should be processed by script, never pasted wholesale into a conversation.

## Convention

- Snapshots live in `docs/offline/` of the target repo (one file per page).
- Filename: slugified URL — `https://example.com/great-guide/` → `example-com-great-guide.md` (scheme/www/query stripped, non-alphanumerics → `-`, max ~90 chars, lowercase).
- Every snapshot starts with a provenance header:

```markdown
# Offline cache: <slug>

> Source: <original URL>
> Retrieved: <YYYY-MM-DD> (local snapshot for offline reference; content belongs to its authors)

---

<page text, headings converted to markdown # levels>
```

## Usage

```bash
python3 <this-skill-dir>/scripts/snap.py URL...          # one or more URLs
python3 <this-skill-dir>/scripts/snap.py @urls.txt       # batch: one URL per line
python3 <this-skill-dir>/scripts/snap.py --force URL     # re-fetch even if cached
```

Behavior:
- Skips URLs whose snapshot already exists unless `--force` (reports `(cached)`).
- Fails loudly per URL on non-200 HTTP, tiny/blocked responses (<500 bytes raw or <400 chars text), or parse errors — printed under `FAILED:` at the end; never silently skipped.
- Strips `script/style/noscript/svg/iframe/header/footer/nav` before text extraction.
- Requires `beautifulsoup4` (`python3 -c "import bs4"` to check).
- Prefers batch runs via script so raw page bytes stay out of the agent conversation.

## Pairing rule

Every external link added to a project doc should get an offline snapshot, and the doc should link **both**, with paths relative to the referencing file:

```markdown
[Guide Name](https://example.com/guide) · [offline](offline/guide.md)
```

## What cannot be cached

JS-only shells (empty rendered DOM), videos, and paywalled pages produce thin or empty snapshots. Keep the live link only for those and note the limitation in the referencing doc if the source matters.

## Escalation

If a fetch is bot-blocked (DataDome, CAPTCHA, 403 wall), do **not** retry with curl or rapid loops — switch to the `bot-protected-fetching` skill (paced agent-browser capture with stop-on-block).
