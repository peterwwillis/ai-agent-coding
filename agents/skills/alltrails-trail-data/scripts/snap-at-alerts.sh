#!/bin/bash
# Re-capture alert text for trails whose page shows "N alerts" but whose alert text
# wasn't captured. Clicks the "N alerts" chip via a snapshot @ref (agent-browser has
# no text-engine selectors — CSS/refs only), expands "more" the same way, then reads
# the Alerts modal. Merges results into ~/.cache/tmp/at_details_final.json.
# Usage: scripts/snap-at-alerts.sh <list-file>   # "<slug> <url>" lines
set -u
LIST="${1:?usage: snap-at-alerts.sh <list-file with 'slug url' lines>}"
GAP="${AT_GAP:-30}"
LOG="$HOME/.cache/tmp/at_alerts.log"
FINAL="$HOME/.cache/tmp/at_details_final.json"
TMP="$HOME/.cache/tmp"
: > "$LOG"

ISBLOCK_JS='JSON.stringify({blocked: (/captcha-delivery/.test(document.documentElement.outerHTML) || document.title === "alltrails.com" || /verification required|temporarily restricted|unusual activity/i.test(document.body.innerText) || document.body.innerText.length < 100)})'
GRAB_JS='JSON.stringify({alerts:[...document.querySelectorAll("[class*=AlertsModalContent_content]")].map(e=>e.innerText.replace(/\s*\n?less$/,"").replace(/\n/g," | "))})'

n=0
total=$(grep -c . "$LIST")
while read -r slug url; do
  [ -z "${slug:-}" ] && continue
  n=$((n+1))
  echo "== [$n/$total] $slug $(date +%T)" >> "$LOG"
  agent-browser open "$url" >> "$LOG" 2>&1
  sleep 8
  blockout=$(agent-browser eval "$ISBLOCK_JS" 2>>"$LOG")
  if echo "$blockout" | tr -d '\\' | grep -q '"blocked":true' || ! echo "$blockout" | tr -d '\\' | grep -q '"blocked":false'; then
    echo "   *** BLOCK/UNREADABLE PAGE ($blockout) — STOPPING. Remaining $(($total - n + 1)) -> $TMP/at_alerts_resume.txt ***" >> "$LOG"
    { echo "$slug $url"; tail -n +"$((n+1))" "$LIST"; } > "$TMP/at_alerts_resume.txt"
    echo "== ABORTED-BLOCK $(date +%T)" >> "$LOG"
    exit 3
  fi

  ref=$(agent-browser snapshot -i 2>>"$LOG" | grep -oE '"[0-9]+ alerts?" \[ref=e[0-9]+\]' | grep -oE 'e[0-9]+' | head -1)
  if [ -z "$ref" ]; then
    echo "   no alert chip ref found in snapshot — recording no-alerts" >> "$LOG"
    python3 - "$slug" <<'PYEOF'
import json, sys, os
slug = sys.argv[1]
f = os.path.expanduser('~/.cache/tmp/at_details_final.json')
d = json.load(open(f))
d[slug]['hasAlert'] = {'n': ''}
d[slug]['alerts'] = []
json.dump(d, open(f, 'w'))
PYEOF
    sleep "$GAP"
    continue
  fi
  agent-browser click "@$ref" >> "$LOG" 2>&1
  sleepj() { sleep $(( $1 + (RANDOM % ($2 + 1)) )); }
  sleepj 2 2
  if agent-browser eval "$ISBLOCK_JS" 2>>"$LOG" | grep -q '"blocked":true'; then
    echo "   *** BLOCK AFTER CLICK — stopping. Remaining -> $TMP/at_alerts_resume.txt ***" >> "$LOG"
    { echo "$slug $url"; tail -n +"$((n+1))" "$LIST"; } > "$TMP/at_alerts_resume.txt"
    echo "== ABORTED-BLOCK $(date +%T)" >> "$LOG"
    exit 3
  fi
  mref=$(agent-browser snapshot -i 2>>"$LOG" | grep -oiE 'button "more" \[ref=e[0-9]+\]' | grep -oE 'e[0-9]+' | tail -1)
  [ -n "$mref" ] && { agent-browser click "@$mref" >> "$LOG" 2>&1; sleepj 1 2; }
  alerts=$(agent-browser eval "$GRAB_JS" 2>>"$LOG")
  agent-browser press Escape >> "$LOG" 2>&1
  ALERTS="$alerts" python3 - "$slug" <<'PYEOF'
import json, sys, os
slug = sys.argv[1]
f = os.path.expanduser('~/.cache/tmp/at_details_final.json')
d = json.load(open(f))
d[slug]['alerts'] = json.loads(os.environ['ALERTS']).get('alerts', [])
json.dump(d, open(f, 'w'))
PYEOF
  echo "   captured: $alerts" >> "$LOG"
  sleepj "$GAP" 10
done < "$LIST"
echo "== DONE $(date +%T)" >> "$LOG"
