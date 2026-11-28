#!/bin/bash
# Slow-paced pass over every cached AllTrails trail page (logged-in agent-browser session).
# Extracts per trail: Google Maps directions link (trailhead coords) + any trail alerts
# (clicked open, "more" expanded). Results as JSONL appended to ~/.cache/tmp/at_details.jsonl.
#
# BLOCK SAFETY (lesson from 2026-10-04 incident): before touching each page we probe for
# DataDome challenge markers. If ANY block/captcha/"temporarily restricted" state is seen,
# the run STOPS IMMEDIATELY (exit 3) and writes the not-yet-processed remainder to
# ~/.cache/tmp/at_det_resume.txt for a later attempt. We never keep requesting through a block.
#
# Usage: AT_GAP=45 scripts/snap-at-details.sh <list-file>   # lines: "<slug> <url>"
set -u
LIST="${1:?usage: snap-at-details.sh <list-file with 'slug url' lines>}"
GAP="${AT_GAP:-45}"   # seconds between pages
LOG="$HOME/.cache/tmp/at_details.log"
OUT="$HOME/.cache/tmp/at_details.jsonl"
TMP="$HOME/.cache/tmp"
: >> "$LOG"

# BLOCK check: DataDome interstitial has title 'alltrails.com', tiny body text, and/or
# captcha-delivery.com scripts; the restricted page says 'temporarily restricted'.
ISBLOCK_JS='JSON.stringify({blocked: (/captcha-delivery/.test(document.documentElement.outerHTML) || document.title === "alltrails.com" || /verification required|temporarily restricted|unusual activity/i.test(document.body.innerText) || document.body.innerText.length < 100)})'

check_block() { # echoes "1" if blocked
  agent-browser eval "$ISBLOCK_JS" 2>>"$LOG" | grep -q '"blocked":true' && echo 1 || echo 0
}

COORDS_JS='JSON.stringify({coords:(()=>{const a=[...document.querySelectorAll("a[href*=maps]")].find(a=>/maps\/dir/.test(a.href)); return a?a.href:null})()})'
HASALERT_JS='JSON.stringify({n:(()=>{const b=[...document.querySelectorAll("button,a")].find(e=>/^\d+ alerts?$/.test(e.innerText.trim())); return b?b.innerText.trim():""})()})'
CLICKALERT_JS='(()=>{const b=[...document.querySelectorAll("button,a")].find(e=>/^\d+ alerts?$/.test(e.innerText.trim())); if(b){b.click(); return "clicked";} return "none";})()'
EXPAND_JS='(()=>{const m=document.querySelector("[class*=AlertsModalContent_content]"); if(!m) return "nomodal"; const more=[...m.closest("[class*=Modal]").querySelectorAll("button,[role=button]")].find(b=>b.innerText.trim().toLowerCase()==="more"); if(more){more.click(); return "expanded";} return "nomore";})()'
GRAB_JS='JSON.stringify({alerts:[...document.querySelectorAll("[class*=AlertsModalContent_content]")].map(e=>e.innerText.replace(/\s*\n?less$/,"").replace(/\n/g," | "))})'

RESUME="$TMP/at_det_resume.txt"
: > "$RESUME"

emit_one() { # slug url — evals on ALREADY-LOADED page
  local slug="$1" url="$2" coords hasalert alerts
  coords=$(agent-browser eval "$COORDS_JS" 2>>"$LOG")
  hasalert=$(agent-browser eval "$HASALERT_JS" 2>>"$LOG")
  alerts='[]'
  if echo "$hasalert" | grep -qv '"n":""'; then
    agent-browser eval "$CLICKALERT_JS" >> "$LOG" 2>&1
    sleep 2
    agent-browser eval "$EXPAND_JS" >> "$LOG" 2>&1
    sleep 1
    alerts=$(agent-browser eval "$GRAB_JS" 2>>"$LOG")
    agent-browser press Escape >> "$LOG" 2>&1
  fi
  printf '{"slug":"%s","url":"%s","coords":%s,"hasAlert":%s,"alerts":%s}\n' \
    "$slug" "$url" "$coords" "$hasalert" "$alerts" >> "$OUT"
  echo "   ok $hasalert" >> "$LOG"
}

n=0
total=$(grep -c . "$LIST")
consecutive_load_fail=0
while read -r slug url; do
  [ -z "${slug:-}" ] && continue
  n=$((n+1))
  echo "== [$n/$total] $slug $(date +%T)" >> "$LOG"
  agent-browser open "$url" >> "$LOG" 2>&1
  sleep 8
  if [ "$(check_block)" = "1" ]; then
    echo "   *** BLOCK DETECTED — STOPPING IMMEDIATELY. Remaining $(($total - n + 1)) trails written to $RESUME ***" >> "$LOG"
    { echo "$slug $url"; tail -n +"$((n+1))" "$LIST"; } >> "$RESUME"
    echo "== ABORTED-BLOCK $(date +%T)" >> "$LOG"
    exit 3
  fi
  body_size=$(agent-browser get text body 2>/dev/null | wc -c)
  if [ "$body_size" -lt 400 ]; then
    consecutive_load_fail=$((consecutive_load_fail+1))
    echo "   LOAD-FAIL size=$body_size ($consecutive_load_fail consecutive)" >> "$LOG"
    if [ "$consecutive_load_fail" -ge 3 ]; then
      echo "   *** 3 CONSECUTIVE LOAD FAILURES — treating as block. Remaining written to $RESUME ***" >> "$LOG"
      { echo "$slug $url"; tail -n +"$((n+1))" "$LIST"; } >> "$RESUME"
      echo "== ABORTED-LOADFAILS $(date +%T)" >> "$LOG"
      exit 3
    fi
    echo "$slug $url" >> "$RESUME"
    sleep "$GAP"
    continue
  fi
  consecutive_load_fail=0
  emit_one "$slug" "$url"
  sleep "$GAP"
done < "$LIST"
echo "== DONE $(date +%T)" >> "$LOG"
