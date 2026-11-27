#!/bin/sh
# Tests for bin/agents-skills-link.sh, using a throwaway repo tree and store.
set -eu

repo_root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
tmp_parent=${HOME}/.cache/tmp
mkdir -p "$tmp_parent"
tmp=$(mktemp -d "$tmp_parent/agents-skills-link-test.XXXXXX")
trap 'rm -rf "$tmp"' EXIT INT TERM

fail() { echo "FAIL: $*" >&2; exit 1; }
pass() { echo "ok - $*"; }

fake="$tmp/repo"
mkdir -p "$fake/bin" "$fake/agents/skills"
cp "$repo_root/bin/agents-skills-link.sh" "$fake/bin/"
link="$fake/bin/agents-skills-link.sh"
store="$tmp/store"

# 1. no authored skills yet is a no-op, not an error.
"$link" --dest "$store" --check > "$tmp/o1" 2>&1 || fail "empty skills dir should exit 0"
pass "empty skills directory is a no-op"

# 2. invalid frontmatter fails loudly.
mkdir -p "$fake/agents/skills/bad-skill"
printf -- '---\nname: wrong-name\ndescription: nope\n---\nbody\n' > "$fake/agents/skills/bad-skill/SKILL.md"
if "$link" --dest "$store" --check > "$tmp/o2" 2>&1; then
    fail "name/dir mismatch should exit 2"
fi
pass "frontmatter name mismatch is rejected"

rm -rf "$fake/agents/skills/bad-skill"
mkdir -p "$fake/agents/skills/good-skill"
printf -- '---\nname: good-skill\ndescription: Use when testing the linker.\n---\nbody\n' > "$fake/agents/skills/good-skill/SKILL.md"

# 3. missing store entry: check exits 1, apply links, check goes clean.
if "$link" --dest "$store" --check > "$tmp/o3" 2>&1; then
    fail "check should report a missing link"
fi
"$link" --dest "$store" --apply > "$tmp/o4" 2>&1 || fail "apply failed: $(cat "$tmp/o4")"
[ -L "$store/good-skill" ] || fail "link not created"
[ "$(readlink "$store/good-skill")" = "$fake/agents/skills/good-skill" ] || fail "link target wrong"
"$link" --dest "$store" --check > "$tmp/o5" 2>&1 || fail "check after apply: $(cat "$tmp/o5")"
pass "apply creates the symlink and check goes clean"

# 4. a real directory is left alone unless --replace is asked for.
rm "$store/good-skill"
mkdir -p "$store/good-skill"
printf 'local copy\n' > "$store/good-skill/SKILL.md"
"$link" --dest "$store" --apply > "$tmp/o6" 2>&1 || fail "apply with real dir failed"
[ ! -L "$store/good-skill" ] || fail "real dir replaced without --replace"
grep -q 'local copy' "$store/good-skill/SKILL.md" || fail "real dir content lost"
"$link" --dest "$store" --apply --replace > "$tmp/o7" 2>&1 || fail "--replace failed"
[ -L "$store/good-skill" ] || fail "--replace did not link"
ls "$store"/good-skill.pre-link-* > /dev/null 2>&1 || fail "--replace did not back up"
pass "real skill dir is preserved, --replace backs up and links"

# 5. a wrong link is relinked.
rm "$store/good-skill"
ln -s /nonexistent "$store/good-skill"
"$link" --dest "$store" --apply > "$tmp/o8" 2>&1 || fail "relink failed"
[ "$(readlink "$store/good-skill")" = "$fake/agents/skills/good-skill" ] || fail "wrong link not fixed"
pass "wrong symlink target is corrected"

# 6. --list prints authored skills only.
"$link" --list > "$tmp/o9" 2>&1 || fail "--list failed"
grep -qx 'good-skill' "$tmp/o9" || fail "--list missing good-skill"
grep -qx 'bad-skill' "$tmp/o9" && fail "--list included a skill without valid frontmatter"
pass "--list shows authored skills"

# 7. unmanaged entries in the store are reported, never touched.
mkdir -p "$store/upstream-skill"
printf 'upstream\n' > "$store/upstream-skill/SKILL.md"
"$link" --dest "$store" --apply > "$tmp/o10" 2>&1 || fail "apply with unmanaged entry failed"
grep -q 'unmanaged' "$tmp/o10" || fail "unmanaged entry not reported"
[ -f "$store/upstream-skill/SKILL.md" ] || fail "unmanaged entry was modified"
pass "unmanaged store entries are reported and untouched"

echo "all agents-skills-link tests passed"
