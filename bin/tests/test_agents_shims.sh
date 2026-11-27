#!/bin/sh
# Tests for bin/agents-shims.sh. Uses a throwaway $HOME so nothing real moves.
set -eu

repo_root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
shims="$repo_root/bin/agents-shims.sh"
targets_src="$repo_root/agents/targets.tsv"

tmp_parent=${HOME}/.cache/tmp
mkdir -p "$tmp_parent"
tmp=$(mktemp -d "$tmp_parent/agents-shims-test.XXXXXX")
trap 'rm -rf "$tmp"' EXIT INT TERM

fail() { echo "FAIL: $*" >&2; exit 1; }
pass() { echo "ok - $*"; }

home="$tmp/home"
mkdir -p "$home/.agents"
targets="$tmp/targets.tsv"
cp "$targets_src" "$targets"
canonical="$home/.agents/AGENTS.md"

# 1. missing canonical file is a usage error.
if HOME="$home" "$shims" --targets "$targets" --check > "$tmp/o1" 2>&1; then
    fail "missing canonical file should exit 2"
fi
pass "missing canonical file is refused"

printf '# rules\n' > "$canonical"

# 2. check reports pending work, then apply creates the shims.
if HOME="$home" "$shims" --targets "$targets" --check > "$tmp/o2" 2>&1; then
    fail "check should report pending shims"
fi
HOME="$home" "$shims" --targets "$targets" --apply > "$tmp/o3" 2>&1 || fail "apply failed: $(cat "$tmp/o3")"
for f in .pi/agent/AGENTS.md .claude/CLAUDE.md .config/opencode/AGENTS.md .gemini/GEMINI.md; do
    [ -L "$home/$f" ] || fail "shim not created: $f"
    [ "$(readlink "$home/$f")" = "$canonical" ] || fail "shim points elsewhere: $f"
done
pass "apply creates one shim per agent, all pointing at the canonical file"

# 3. now in sync.
HOME="$home" "$shims" --targets "$targets" --check > "$tmp/o4" 2>&1 || fail "check after apply: $(cat "$tmp/o4")"
pass "check is clean after apply"

# 4. an existing real file is never replaced without --replace.
rm "$home/.claude/CLAUDE.md"
printf 'my own claude rules\n' > "$home/.claude/CLAUDE.md"
HOME="$home" "$shims" --targets "$targets" --apply > "$tmp/o5" 2>&1 || fail "apply with real file failed"
[ ! -L "$home/.claude/CLAUDE.md" ] || fail "real file was replaced without --replace"
grep -q 'my own claude rules' "$home/.claude/CLAUDE.md" || fail "real file content lost"
pass "existing real file is reported and left alone"

# 5. --replace backs it up and shims it.
HOME="$home" "$shims" --targets "$targets" --apply --replace > "$tmp/o6" 2>&1 || fail "replace failed"
[ -L "$home/.claude/CLAUDE.md" ] || fail "--replace did not create the shim"
ls "$home/.claude"/CLAUDE.md.pre-shim-* > /dev/null 2>&1 || fail "--replace did not back up the file"
pass "--replace backs up and links"

# 6. a symlink pointing somewhere else is relinked.
rm "$home/.gemini/GEMINI.md"
ln -s /nonexistent "$home/.gemini/GEMINI.md"
HOME="$home" "$shims" --targets "$targets" --apply > "$tmp/o7" 2>&1 || fail "relink failed"
[ "$(readlink "$home/.gemini/GEMINI.md")" = "$canonical" ] || fail "wrong link not corrected"
pass "wrong symlink target is corrected"

# 7. a real skills dir is left alone, a missing one is linked.
rm -f "$home/.claude/skills"
rm -rf "$home/.agents/skills"
mkdir -p "$home/.claude/skills/some-skill"
HOME="$home" "$shims" --targets "$targets" --apply > "$tmp/o8" 2>&1 || fail "skills pass failed"
[ -d "$home/.claude/skills" ] && [ ! -L "$home/.claude/skills" ] || fail "real skills dir was replaced"
[ -L "$home/.pi/agent/skills" ] || fail "missing skills dir was not linked"
pass "real skills dirs are left alone, missing ones are linked"

# 8. --no-skills skips the skills checks entirely.
rm -rf "$home/.pi/agent/skills"
HOME="$home" "$shims" --targets "$targets" --apply --no-skills > "$tmp/o9" 2>&1 || fail "--no-skills failed"
[ ! -e "$home/.pi/agent/skills" ] || fail "--no-skills still created a skills link"
pass "--no-skills skips skills wiring"

echo "all agents-shims tests passed"
