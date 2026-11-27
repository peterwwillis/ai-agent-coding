#!/bin/sh
# Tests for agents/skills/setup-ai-agent-repo/scripts/check-repo.sh.
set -eu

repo_root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
check="$repo_root/agents/skills/setup-ai-agent-repo/scripts/check-repo.sh"

tmp_parent=${HOME}/.cache/tmp
mkdir -p "$tmp_parent"
tmp=$(mktemp -d "$tmp_parent/check-repo-test.XXXXXX")
trap 'rm -rf "$tmp"' EXIT INT TERM

fail() { echo "FAIL: $*" >&2; exit 1; }
pass() { echo "ok - $*"; }

make_good_repo() { # make_good_repo <dir>
    d=$1
    rm -rf "$d"
    mkdir -p "$d"
    git -C "$d" init -q 2>/dev/null || git init -q "$d"
    cat > "$d/AGENTS.md" <<'EOF'
# Agent instructions

## Quick reference

```sh
make check   # tests + lint
```

## Issue tracking

This project uses dingles. Never parse the store directly.

## Quality gate

`make check` must pass before every commit.

## Commits

One commit per coherent change.

## Learnings (hard-won)

- `EADDRINUSE` after a crash = stale socket; probe before removing.

## Safety

No `/tmp` writes, no `sudo`, no unapproved internet posts.
EOF
    printf 'IMPORTANT: Review [AGENTS.md](AGENTS.md) first.\n' > "$d/CLAUDE.md"
    mkdir -p "$d/.agents/skills/good-skill"
    printf -- '---\nname: good-skill\ndescription: Use when testing.\n---\nbody\n' \
        > "$d/.agents/skills/good-skill/SKILL.md"
    printf 'check:\n\t@true\n' > "$d/Makefile"
    printf '.pi/\n.opencode/\n.dingles/issues\n.dingles/state.json\n.scratch/\n' > "$d/.gitignore"
    git -C "$d" add -A >/dev/null 2>&1
}

# 1. a correctly set-up repo passes, even with --strict.
good="$tmp/good"
make_good_repo "$good"
"$check" "$good" --strict --quiet > "$tmp/o1" 2>&1 || fail "good repo failed strict check: $(cat "$tmp/o1")"
pass "template-shaped repo passes --strict"

# 2. a missing AGENTS.md is an error.
bad="$tmp/bad"
make_good_repo "$bad"
rm "$bad/AGENTS.md"
git -C "$bad" add -A >/dev/null 2>&1
if "$check" "$bad" --quiet > "$tmp/o2" 2>&1; then fail "missing AGENTS.md should fail"; fi
grep -q 'AGENTS.md missing' "$tmp/o2" || fail "missing AGENTS.md not reported"
pass "missing AGENTS.md is an error"

# 3. a broken relative markdown link is an error.
make_good_repo "$bad"
printf '\nSee [the plan](docs/plan.md).\n' >> "$bad/AGENTS.md"
git -C "$bad" add -A >/dev/null 2>&1
if "$check" "$bad" --quiet > "$tmp/o3" 2>&1; then fail "broken link should fail"; fi
grep -q 'docs/plan.md' "$tmp/o3" || fail "broken link not named"
pass "broken relative link is an error"

# 4. links inside fenced code blocks are ignored.
make_good_repo "$bad"
cat >> "$bad/CLAUDE.md" <<'EOF'

```
[not a link](missing.md)
```
EOF
git -C "$bad" add -A >/dev/null 2>&1
"$check" "$bad" --quiet > "$tmp/o4" 2>&1 || fail "fenced code link was treated as real: $(cat "$tmp/o4")"
pass "links in code fences are ignored"

# 5. skill frontmatter name mismatch is an error.
make_good_repo "$bad"
printf -- '---\nname: other-name\ndescription: x\n---\n' > "$bad/.agents/skills/good-skill/SKILL.md"
git -C "$bad" add -A >/dev/null 2>&1
if "$check" "$bad" --quiet > "$tmp/o5" 2>&1; then fail "frontmatter mismatch should fail"; fi
grep -q 'name' "$tmp/o5" || fail "frontmatter mismatch not reported"
pass "skill frontmatter mismatch is an error"

# 6. markdown TODO lists next to a tracker are warnings; --strict makes them fail.
make_good_repo "$bad"
mkdir -p "$bad/.dingles"
printf '# notes\n\n- [ ] do the thing\n' > "$bad/NOTES.md"
git -C "$bad" add -A >/dev/null 2>&1
"$check" "$bad" --quiet > "$tmp/o6" 2>&1 || fail "TODO list should be a warning, not an error"
grep -q 'markdown TODO' "$tmp/o6" || fail "TODO list not reported"
if "$check" "$bad" --strict --quiet > "$tmp/o7" 2>&1; then fail "--strict should fail on warnings"; fi
pass "TODO lists warn, and fail under --strict"

# 7. a tracked .env is an error; .env.example is fine.
make_good_repo "$bad"
printf 'X=1\n' > "$bad/.env"
printf 'X=\n' > "$bad/.env.example"
git -C "$bad" add -A >/dev/null 2>&1
if "$check" "$bad" --quiet > "$tmp/o8" 2>&1; then fail "tracked .env should fail"; fi
grep -q 'possible secret' "$tmp/o8" || fail "tracked .env not reported"
grep -q '.env.example' "$tmp/o8" && fail ".env.example should not be reported"
pass "tracked secrets are errors, examples are not"

# 8. a declared gate with no Makefile target is an error.
make_good_repo "$bad"
printf 'test:\n\t@true\n' > "$bad/Makefile"
git -C "$bad" add -A >/dev/null 2>&1
if "$check" "$bad" --quiet > "$tmp/o9" 2>&1; then fail "missing check target should fail"; fi
grep -q "no 'check' target" "$tmp/o9" || fail "missing check target not reported"
pass "declared gate must exist"

# 9. a missing .gitignore entry for agent state is a warning.
make_good_repo "$bad"
printf '.dingles/issues\n.dingles/state.json\n' > "$bad/.gitignore"
git -C "$bad" add -A >/dev/null 2>&1
"$check" "$bad" --quiet > "$tmp/o10" 2>&1 || fail "missing ignore should warn only"
grep -q '.pi/' "$tmp/o10" || fail "missing .pi/ ignore not reported"
pass "missing agent-state ignore warns"

echo "all check-repo tests passed"
