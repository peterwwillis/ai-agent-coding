#!/bin/sh
# Tests for bin/agents-install.sh sequencing, using a throwaway $HOME.
set -eu

repo_root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
wrapper="$repo_root/bin/agents-install.sh"

tmp_parent=${HOME}/.cache/tmp
mkdir -p "$tmp_parent"
tmp=$(mktemp -d "$tmp_parent/agents-install-test.XXXXXX")
trap 'rm -rf "$tmp"' EXIT INT TERM

fail() { echo "FAIL: $*" >&2; exit 1; }
pass() { echo "ok - $*"; }

home="$tmp/home"
mkdir -p "$home/.agents/skills"

# 1. check on a fresh home reports pending work and writes nothing.
if HOME="$home" "$wrapper" --check --skip-skills > "$tmp/o1" 2>&1; then
    fail "check on fresh home should exit 1"
fi
[ ! -e "$home/.agents/AGENTS.md" ] || fail "check created the canonical file"
pass "check reports pending work without writing"

# 2. apply seeds the canonical file and creates every shim.
HOME="$home" "$wrapper" --apply --skip-skills > "$tmp/o2" 2>&1 ||
    fail "apply failed: $(cat "$tmp/o2")"
grep -q 'AGENTS-SYNC:10-autonomy-and-consent' "$home/.agents/AGENTS.md" || fail "chunks not written"
for f in .pi/agent/AGENTS.md .claude/CLAUDE.md .config/opencode/AGENTS.md .gemini/GEMINI.md; do
    [ -L "$home/$f" ] || fail "missing shim: $f"
done
pass "apply seeds the file and links every agent"

# 3. second check is clean.
HOME="$home" "$wrapper" --check --skip-skills > "$tmp/o3" 2>&1 || fail "check after apply: $(cat "$tmp/o3")"
pass "check is clean after apply"

# 4. an existing real instruction file is kept unless --replace is passed.
rm "$home/.claude/CLAUDE.md"
printf 'my claude rules\n' > "$home/.claude/CLAUDE.md"
HOME="$home" "$wrapper" --apply --skip-skills > "$tmp/o4" 2>&1 || fail "apply with real file failed"
[ ! -L "$home/.claude/CLAUDE.md" ] || fail "real file replaced without --replace"
HOME="$home" "$wrapper" --apply --skip-skills --replace > "$tmp/o5" 2>&1 || fail "--replace failed"
[ -L "$home/.claude/CLAUDE.md" ] || fail "--replace did not shim"
ls "$home/.claude"/CLAUDE.md.pre-shim-* > /dev/null 2>&1 || fail "--replace did not back up"
pass "--replace is opt-in and backs up"

# 5. --dry-run with --apply touches nothing.
rm -rf "$home/.agents/AGENTS.md" "$home/.pi"
HOME="$home" "$wrapper" --apply --dry-run --skip-skills > "$tmp/o6" 2>&1 || true
[ ! -e "$home/.agents/AGENTS.md" ] || fail "dry-run wrote the canonical file"
[ ! -e "$home/.pi" ] || fail "dry-run created shims"
pass "dry-run writes nothing"

# 6. skipping a step really skips it.
rm -f "$home/.agents/AGENTS.md"
HOME="$home" "$wrapper" --apply --skip-skills --skip-md --skip-link > "$tmp/o7" 2>&1 || true
[ ! -e "$home/.agents/AGENTS.md" ] || fail "--skip-md still wrote the canonical file"
HOME="$home" "$wrapper" --apply --skip-skills --skip-link --skip-shims > "$tmp/o8" 2>&1 ||
    fail "md-only apply failed: $(cat "$tmp/o8")"
grep -q 'AGENTS-SYNC' "$home/.agents/AGENTS.md" || fail "md step did not run"
pass "step skipping works"

echo "all agents-install tests passed"
