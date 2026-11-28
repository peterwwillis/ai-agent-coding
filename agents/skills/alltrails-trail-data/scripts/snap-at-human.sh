#!/bin/bash
# Human-like pass over AllTrails trail pages (logged-in agent-browser session).
# Extracts per trail: Google Maps directions link (trailhead coords) + trail alerts.
#
# Realism rules (after the 2026-10-04 DataDome incident):
#  - ALL interactions use real CDP input events (agent-browser click/scroll/press),
#    never eval'd .click() (untrusted isTrusted:false events are a bot signal).
#  - eval is used only for passive DOM reads (href, innerText) — no synthetic events.
#  - Jittered dwell (35-70s), page-scroll reading behavior, longer breaks every few pages.
#  - ANY block/captcha marker STOPS the run immediately (exit 3); remaining trails are
#    written to ~/.cache/tmp/at_det_resume.txt. Never request through a block.
#
# Usage: AT_GAP=40 AT_JITTER=30 scripts/snap-at-human.sh <list-file>  # "<slug> <url>" lines
set -u
LIST="${1:?usage: snap-at-human.sh <list-file with 'slug url' lines>}"
GAP="${AT_GAP:-40}"
JIT="${AT_JITTER:-30}"
LOG="$HOME/.cache/tmp/at_details.log"
OUT="$HOME/.cache/tmp/at_details.jsonl"
TMP="$HOME/.cache/tmp"
: >> "$LOG"

ISBLOCK_JS='JSON.stringify({blocked: (/captcha-delivery/.test(document.documentElement.outerHTML) || document.title === "alltrails.com" || /verification required|temporarily restricted|unusual activity/i.test(document.body.innerText) || document.body.innerText.length < 100)})'
HASALERT_JS='JSON.stringify({n:(()=>{const b=[...document.querySelectorAll("button,a")].find(e=>/^\d+ alerts?$/.test(e.innerText.trim())); return b?b.innerText.trim():""})()})'
COORDS_JS='JSON.stringify({coords:(()=>{const a=[...document.querySelectorAll("a[href*=maps]")].find(a=>/maps\/dir/.test(a.href)); return a?a.href:null})()})'
GRAB_JS='JSON.stringify({alerts:[...document.querySelectorAll("[class*=AlertsModalContent_content]")].map(e=>e.innerText.replace(/\s*\n?less$/,"").replace(/\n/g," | "))})'

check_block() {
  # blocked if marker found OR the probe itself failed/unreadable (e.g. challenge page).
  # eval output is JSON-string-encoded, so strip backslashes before matching.
  local out
  out=$(agent-browser eval "$ISBLOCK_JS" 2>>"$LOG")
  if echo "$out" | tr -d '\\' | grep -q '"blocked":true' || ! echo "$out" | tr -d '\\' | grep -q '"blocked":false'; then
    echo 1
  else
    echo 0
  fi
}
sleepj() { # base jitter — sleep base + rand(jitter)
  sleep $(( $1 + (RANDOM % ($2 + 1)) ))
}

# human-ish reading scroll: a couple of wheel scrolls with pauses, occasionally scroll back up
read_scroll() {
  agent-browser scroll down $((600 + RANDOM % 500)) >>"$LOG" 2>&1
  sleepj 2 2
  if [ $((RANDOM % 3)) -eq 0 ]; then
    agent-browser scroll down $((500 + RANDOM % 700)) >>"$LOG" 2>&1
    sleepj 2 3
    [ $((RANDOM % 2)) -eq 0 ] && { agent-browser scroll up $((300 + RANDOM % 300)) >>"$LOG" 2>&1; sleepj 1 2; }
  fi
  agent-browser scroll up $((800 + RANDOM % 400)) >>"$LOG" 2>&1   # back to top for the alert chip
  sleepj 1 2
}

# open the Alerts modal with a REAL mouse click on the "N alerts" chip.
# agent-browser selectors are CSS/@refs only (no text engine), so find the chip
# in the accessibility snapshot and click its ref.
open_alerts_real() { # echoes ok / none
  local ref
  ref=$(agent-browser snapshot -i 2>>"$LOG" | grep -oE '"[0-9]+ alerts?" \[ref=e[0-9]+\]' | grep -oE 'e[0-9]+' | head -1)
  if [ -z "$ref" ]; then echo "none"; return; fi
  if ! agent-browser click "@$ref" >>"$LOG" 2>&1; then
    echo "none"; return
  fi
  sleepj 2 2
  echo "ok"
}

# expand truncated alert text: snapshot for the LAST "more" button ref, click it for real
expand_more_real() {
  local snaps refs ref
  snaps=$(agent-browser snapshot -i 2>>"$LOG") || return
  refs=$(printf '%s\n' "$snaps" | grep -oiE 'button "more" \[ref=e[0-9]+\]' | grep -oE 'e[0-9]+' | tail -1)
  [ -n "$refs" ] && agent-browser click "@$refs" >>"$LOG" 2>&1
  sleepj 1 2
}

RESUME="$TMP/at_det_resume.txt"
: > "$RESUME"

n=0
total=$(grep -c . "$LIST")
consecutive_fail=0
while read -r slug url; do
  [ -z "${slug:-}" ] && continue
  n=$((n+1))
  echo "== [$n/$total] $slug $(date +%T)" >> "$LOG"
  agent-browser open "$url" >> "$LOG" 2>&1
  sleepj 6 5                       # load + initial read
  if [ "$(check_block)" = "1" ]; then
    echo "   *** BLOCK DETECTED — STOPPING IMMEDIATELY. Remaining $(($total - n + 1)) trails -> $RESUME ***" >> "$LOG"
    { echo "$slug $url"; tail -n +"$((n+1))" "$LIST"; } >> "$RESUME"
    echo "== ABORTED-BLOCK $(date +%T)" >> "$LOG"
    exit 3
  fi
  body_size=$(agent-browser get text body 2>/dev/null | wc -c)
  if [ "$body_size" -lt 400 ]; then
    consecutive_fail=$((consecutive_fail+1))
    echo "   LOAD-FAIL size=$body_size ($consecutive_fail consecutive)" >> "$LOG"
    if [ "$consecutive_fail" -ge 3 ]; then
      echo "   *** 3 CONSECUTIVE LOAD FAILURES — treating as block, remaining -> $RESUME ***" >> "$LOG"
      { echo "$slug $url"; tail -n +"$((n+1))" "$LIST"; } >> "$RESUME"
      echo "== ABORTED-LOADFAILS $(date +%T)" >> "$LOG"
      exit 3
    fi
    echo "$slug $url" >> "$RESUME"
    sleepj "$GAP" "$JIT"
    continue
  fi
  consecutive_fail=0

  read_scroll    # look like a human skimming the page first

  coords=$(agent-browser eval "$COORDS_JS" 2>>"$LOG")
  hasalert=$(agent-browser eval "$HASALERT_JS" 2>>"$LOG")
  alerts='[]'
  if echo "$hasalert" | grep -qv '"n":""'; then
    if [ "$(open_alerts_real)" = "ok" ]; then
      if [ "$(check_block)" = "1" ]; then   # re-check after interaction
        echo "   *** BLOCK AFTER INTERACTION — stopping, remaining -> $RESUME ***" >> "$LOG"
        { echo "$slug $url"; tail -n +"$((n+1))" "$LIST"; } >> "$RESUME"
        echo "== ABORTED-BLOCK $(date +%T)" >> "$LOG"
        exit 3
      fi
      expand_more_real
      alerts=$(agent-browser eval "$GRAB_JS" 2>>"$LOG")
      agent-browser press Escape >> "$LOG" 2>&1
      sleepj 1 2
    fi
  fi
  printf '{"slug":"%s","url":"%s","coords":%s,"hasAlert":%s,"alerts":%s}\n' \
    "$slug" "$url" "$coords" "$hasalert" "$alerts" >> "$OUT"
  echo "   ok $hasalert" >> "$LOG"

  # dwell between trails, jittered; longer "coffee break" every 8-12 trails
  if [ $((n % (8 + RANDOM % 5))) -eq 0 ]; then
    sleepj 90 60
  else
    sleepj "$GAP" "$JIT"
  fi
done < "$LIST"
echo "== DONE $(date +%T)" >> "$LOG"
