#!/bin/bash
# Slow, paced re-capture of AllTrails trail pages via the logged-in agent-browser session.
# DataDome blocks curl (see scripts/snap.py note), so pages are loaded in the real
# Chrome session (agent-browser) one at a time with generous delays.
#
# Usage: scripts/snap-at.sh <list-file>   # lines: "<slug> <url>"
# Writes docs/offline/<slug>.md; progress log goes to ~/.cache/tmp/at_capture.log.
set -u
LIST="${1:?usage: snap-at.sh <list-file with 'slug url' lines>}"
LOG="$HOME/.cache/tmp/at_capture.log"
TMP="$HOME/.cache/tmp/at_pages"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$REPO/docs/offline"
mkdir -p "$TMP"
: > "$LOG"
TODAY=$(date +%F)

BLOCK_RE="access denied|pardon our interruption|checking your browser|are you a robot|unusual activity|datadome"

save() { # slug url textfile
  {
    echo "# Offline cache: $1"
    echo
    echo "> Source: $2"
    echo "> Retrieved: $TODAY (page text captured via logged-in local browser session; content belongs to AllTrails)"
    echo
    echo "---"
    echo
    cat "$3"
  } > "$OUT/$1.md"
}

fetch_one() { # slug url  -> logs result; queues failures in $TMP/retry.txt
  local slug="$1" url="$2" txt="$TMP/$slug.txt" size badge
  agent-browser open "$url" >> "$LOG" 2>&1
  sleep 7
  agent-browser get text body > "$txt" 2>>"$LOG"
  size=$(wc -c < "$txt")
  if grep -qiE "$BLOCK_RE" "$txt"; then
    echo "   BLOCKED size=$size — cooling down 90s" >> "$LOG"
    echo "$slug $url" >> "$TMP/retry.txt"
    sleep 90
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
  if grep -qE "^Log in$" "$txt"; then
    echo "   WARN: page looks logged-out" >> "$LOG"
  fi
  badge=$(grep -B1 "^Estimated time$" "$txt" | head -1 | tr -d '\n')
  save "$slug" "$url" "$txt"
  echo "   OK size=$size badge=[${badge:-none}]" >> "$LOG"
  sleep 12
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
