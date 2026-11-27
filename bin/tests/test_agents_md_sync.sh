#!/bin/sh
# Tests for bin/agents-md-sync.sh. Run via `make -C bin test` or directly.
set -eu

repo_root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
sync="$repo_root/bin/agents-md-sync.sh"
frag_src="$repo_root/agents/global"

tmp_parent=${HOME}/.cache/tmp
mkdir -p "$tmp_parent"
tmp=$(mktemp -d "$tmp_parent/agents-md-sync-test.XXXXXX")
trap 'rm -rf "$tmp"' EXIT INT TERM

fail() { echo "FAIL: $*" >&2; exit 1; }
pass() { echo "ok - $*"; }

live="$tmp/AGENTS.md"
frags="$tmp/global"
mkdir -p "$frags"
cp -a "$frag_src"/*.md "$frags"/

printf '# My notes\n\nhand written rule\n' > "$live"

# 1. check mode reports drift without touching the file.
if AGENTS_MD_FILE="$live" "$sync" --fragments "$frags" --check > "$tmp/out1" 2>&1; then
    fail "check mode should report drift on an unmanaged file"
fi
printf '# My notes\n\nhand written rule\n' > "$tmp/expected-original"
cmp -s "$live" "$tmp/expected-original" || fail "check mode modified the file"
pass "check reports drift and leaves the file alone"

# 2. apply writes every chunk, wraps it in markers, and backs the file up.
AGENTS_MD_FILE="$live" "$sync" --fragments "$frags" --apply > "$tmp/out2" 2>&1 ||
    fail "apply failed: $(cat "$tmp/out2")"
grep -q '<!-- BEGIN AGENTS-SYNC:00-header -->' "$live" || fail "header chunk missing"
grep -q '<!-- BEGIN AGENTS-SYNC:50-git-and-commit -->' "$live" || fail "git chunk missing"
grep -q 'hand written rule' "$live" || fail "apply lost existing content"
ls "$live".bak-* > /dev/null 2>&1 || fail "apply did not write a backup"
pass "apply installs chunks, keeps existing text, writes a backup"

# 3. second apply is a no-op.
AGENTS_MD_FILE="$live" "$sync" --fragments "$frags" --check > "$tmp/out3" 2>&1 ||
    fail "check after apply should be clean: $(cat "$tmp/out3")"
pass "apply is idempotent"

# 4. hand edits outside the markers survive an update; chunk edits do not.
printf '\n## Private notes\nkeep me\n' >> "$live"
sed -i 's/## Git and commits/## Git and commits (edited by hand)/' "$live"
AGENTS_MD_FILE="$live" "$sync" --fragments "$frags" --apply > "$tmp/out4" 2>&1 || fail "re-apply failed"
grep -q 'keep me' "$live" || fail "hand edit outside markers was lost"
grep -q 'edited by hand' "$live" && fail "hand edit inside a managed chunk survived (should be replaced)"
pass "outside edits survive, inside edits are replaced"

# 5. a changed fragment updates only its own chunk.
sed -i 's/^## Tool usage$/## Tool usage (revised)/' "$frags/20-tool-usage.md"
AGENTS_MD_FILE="$live" "$sync" --fragments "$frags" --apply > "$tmp/out5" 2>&1 || fail "update apply failed"
grep -q '## Tool usage (revised)' "$live" || fail "changed fragment was not synced"
grep -q 'keep me' "$live" || fail "update lost unrelated hand edits"
pass "fragment updates are chunk-local"

# 6. --prune removes chunks whose fragment disappeared.
rm "$frags/60-hosts.md"
AGENTS_MD_FILE="$live" "$sync" --fragments "$frags" --apply --prune > "$tmp/out6" 2>&1 || fail "prune failed"
grep -q 'AGENTS-SYNC:60-hosts' "$live" && fail "pruned chunk still present"
pass "prune removes orphan chunks"

# 7. an unterminated marker is refused, not truncated.
printf '<!-- BEGIN AGENTS-SYNC:50-git-and-commit -->\nno end marker\n' > "$tmp/broken.md"
if AGENTS_MD_FILE="$tmp/broken.md" "$sync" --fragments "$frags" --apply > "$tmp/out7" 2>&1; then
    fail "unterminated marker should exit non-zero"
fi
grep -q 'no end marker' "$tmp/broken.md" || fail "unterminated marker case truncated the file"
pass "unterminated marker is refused"

# 8. missing live file without --seed-from is a usage error; with it, seeded.
if AGENTS_MD_FILE="$tmp/absent.md" "$sync" --fragments "$frags" --apply > "$tmp/out8" 2>&1; then
    fail "missing file should exit non-zero"
fi
AGENTS_MD_FILE="$tmp/absent.md" "$sync" --fragments "$frags" --seed-from "$live" --apply > "$tmp/out9" 2>&1 ||
    fail "seed-from failed: $(cat "$tmp/out9")"
grep -q 'AGENTS-SYNC:20-tool-usage' "$tmp/absent.md" || fail "seeded file missing chunks"
pass "seed-from works and errors without it"

echo "all agents-md-sync tests passed"
