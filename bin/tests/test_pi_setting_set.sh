#!/bin/sh
# Tests for bin/pi-setting-set.sh. Never touches the real Pi settings.
set -eu

repo_root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
setter="$repo_root/bin/pi-setting-set.sh"

tmp_parent=${HOME}/.cache/tmp
mkdir -p "$tmp_parent"
tmp=$(mktemp -d "$tmp_parent/pi-setting-test.XXXXXX")
trap 'rm -rf "$tmp"' EXIT INT TERM

fail() { echo "FAIL: $*" >&2; exit 1; }
pass() { echo "ok - $*"; }

s="$tmp/settings.json"
printf '{"theme":"dark","packages":["a"],"codemode":{"mode":"on"}}\n' > "$s"

# 1. a scalar string is set without disturbing anything else.
"$setter" --file "$s" defaultThinkingLevel high > "$tmp/o1" 2>&1 || fail "scalar set failed: $(cat "$tmp/o1")"
[ "$(jq -r .defaultThinkingLevel "$s")" = high ] || fail "scalar not written"
[ "$(jq -r .theme "$s")" = dark ] || fail "unrelated key changed"
ls "$s".bak-* > /dev/null 2>&1 || fail "no backup written"
pass "scalar set writes a backup and leaves other keys alone"

# 2. nested path.
"$setter" --file "$s" codemode.mode off > "$tmp/o2" 2>&1 || fail "nested set failed"
[ "$(jq -r .codemode.mode "$s")" = off ] || fail "nested value not written"
pass "dotted key path works"

# 3. array append is idempotent and keeps order of first insertion.
"$setter" --file "$s" packages += b > /dev/null 2>&1 || fail "append failed"
"$setter" --file "$s" packages += b > /dev/null 2>&1 || fail "re-append failed"
[ "$(jq -c .packages "$s")" = '["a","b"]' ] || fail "append not unique: $(jq -c .packages "$s")"
pass "array append is unique"

# 4. array remove.
"$setter" --file "$s" packages -= a > /dev/null 2>&1 || fail "remove failed"
[ "$(jq -c .packages "$s")" = '["b"]' ] || fail "remove failed: $(jq -c .packages "$s")"
pass "array remove works"

# 5. boolean/number JSON values are typed; --string forces a string.
"$setter" --file "$s" hideThinkingBlock true > /dev/null 2>&1 || fail "bool set failed"
[ "$(jq -r '.hideThinkingBlock|type' "$s")" = boolean ] || fail "bool not typed"
"$setter" --file "$s" --string version 1.6 > /dev/null 2>&1 || fail "string set failed"
[ "$(jq -r '.version|type' "$s")" = string ] || fail "--string not honoured"
pass "value types are detected, --string overrides"

# 6. dry-run leaves the file untouched.
before=$(cat "$s")
"$setter" --file "$s" --dry-run theme light > "$tmp/o6" 2>&1 || fail "dry-run failed"
[ "$before" = "$(cat "$s")" ] || fail "dry-run modified the file"
pass "dry-run changes nothing"

# 7. a no-op is reported and writes no backup.
count_before=$(ls "$s".bak-* 2>/dev/null | wc -l | tr -d ' ')
"$setter" --file "$s" theme dark > "$tmp/o7" 2>&1 || fail "no-op failed"
grep -q 'no change' "$tmp/o7" || fail "no-op not reported"
count_after=$(ls "$s".bak-* 2>/dev/null | wc -l | tr -d ' ')
[ "$count_before" = "$count_after" ] || fail "no-op wrote a backup"
pass "no-op is a no-op"

# 8. bad input is refused: empty key, missing value, bad JSON, absent file.
if "$setter" --file "$s" --json broken '{nope' > "$tmp/o8" 2>&1; then fail "bad JSON accepted"; fi
if "$setter" --file "$s" "" value > "$tmp/o9" 2>&1; then fail "empty key accepted"; fi
if "$setter" --file "$s" onlykey > "$tmp/o10" 2>&1; then fail "missing value accepted"; fi
if "$setter" --file "$tmp/absent.json" k v > "$tmp/o11" 2>&1; then fail "absent file accepted"; fi
pass "invalid input is refused"

echo "all pi-setting-set tests passed"
