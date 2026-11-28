#!/bin/bash
# paced-capture.sh — slow, paced capture of pages from a bot-protected site via the
# logged-in agent-browser session (headed Chrome + stealth profile).
#
# Generic template: adapt BLOCK_RE and any site-specific checks to the target site
# before running. curl does NOT work on DataDome-protected sites — use this.
#
# Safety: block-marked pages cool down and are queued for the automatic retry pass.
# Tiny loads get one re-check, then are queued too.
#
# Usage:
#   BLOCK_RE='access denied|are you a robot|datadome' OUT_DIR=./docs/offline \
#     scripts/paced-capture.sh <list-file>    # lines: "<slug> <url>"
set -u
LIST="${1:?usage: paced-capture.sh <list-file with 'slug url' lines>}"
GAP="${GAP:-12}"            # seconds between pages
COOLDOWN="${COOLDOWN:-90}"  # cool-down after a detected block page
OUT_DIR="${OUT_DIR:?set OUT_DIR to the snapshot output directory}"
LOG="${LOG:-$HOME/.cache/tmp/paced-capture.log}"
TMP="${TMP:-$HOME/.cache/tmp/paced-capture}"
BLOCK_RE="${BLOCK_RE:-access denied|pardon our interruption|checking your browser|are you a robot|unusual activity|datadome}"
TODAY=$(date +%F)
mkdir -p "$TMP" "$OUT_DIR"
: > "$LOG"

save() { # slug url textfile
  {
    echo "# Offline cache: $1"
    echo
    echo "> Source: $2"
    echo "> Retrieved: $TODAY (page text captured via logged-in local browser session; content belongs to its authors)"
    echo
    echo "---"
    echo
    cat "$3"
  } > "$OUT_DIR/$1.md"
}

fetch_one() { # slug url -> logs result; queues failures in $TMP/retry.txt
  local slug="$1" url="$2" txt="$TMP/$slug.txt" size
  agent-browser open "$url" >> "$LOG" 2>&1
  sleep 7
  agent-browser get text body > "$txt" 2>>"$LOG"
  size=$(wc -c < "$txt")
  if grep -qiE "$BLOCK_RE" "$txt"; then
    echo "   BLOCKED size=$size — cooling down ${COOLDOWN}s" >> "$LOG"
    echo "$slug $url" >> "$TMP/retry.txt"
    sleep "$COOLDOWN"
    return
  fi
  if [ "$size" -lt 400 ]; then
    sleep 30
    agent-browser get text body > "$txt" 2>>"$LOG"
    size=$(wc -c < "$txt")
    if [ "$size" -lt 400 ]; then
      echo "   FAILED size=$size" >> "$LOG"
      echo "$slug $url" >> "$TMP/retry.txt"
      return
    fi
  fi
  save "$slug" "$url" "$txt"
  echo "   OK size=$size" >> "$LOG"
  sleep "$GAP"
}

n=0
total=$(grep -c . "$LIST")
while read -r slug url; do
  [ -z "${slug:-}" ] && continue
  n=$((n+1))
  echo "== [$n/$total] $slug $(date +%T)" >> "$LOG"
  fetch_one "$slug" "$url"
done < "$LIST"

if [ -s "$TMP/retry.txt" ]; then
  echo "== RETRY PASS $(date +%T)" >> "$LOG"
  mv "$TMP/retry.txt" "$TMP/retry0.txt"
  : > "$TMP/retry.txt"
  while read -r slug url; do
    echo "== retry $slug $(date +%T)" >> "$LOG"
    fetch_one "$slug" "$url"
  done < "$TMP/retry0.txt"
fi
echo "== DONE $(date +%T). Still failing:" >> "$LOG"
cat "$TMP/retry.txt" 2>/dev/null >> "$LOG" || true
echo "== END" >> "$LOG"
