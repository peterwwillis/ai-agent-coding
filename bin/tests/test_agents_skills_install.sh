#!/bin/sh
# Tests for bin/agents-skills-install.sh. No network: --check and --dry-run only.
set -eu

repo_root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
install="$repo_root/bin/agents-skills-install.sh"
manifest_src="$repo_root/agents/skills/manifest.txt"

tmp_parent=${HOME}/.cache/tmp
mkdir -p "$tmp_parent"
tmp=$(mktemp -d "$tmp_parent/agents-skills-install-test.XXXXXX")
trap 'rm -rf "$tmp"' EXIT INT TERM

fail() { echo "FAIL: $*" >&2; exit 1; }
pass() { echo "ok - $*"; }

manifest="$tmp/manifest.txt"
lock="$tmp/lock.json"

# 1. --list reports every pair, comments and blanks ignored.
count=$("$install" --manifest "$manifest_src" --list | wc -l | tr -d ' ')
[ "$count" -eq 65 ] || fail "expected 65 manifest entries, got $count"
pass "--list shows $count pinned entries"

# 2. a malformed line is a usage error.
printf 'only-one-field\n' > "$manifest"
if "$install" --manifest "$manifest" --list > "$tmp/o1" 2>&1; then
    fail "malformed manifest should exit 2"
fi
pass "malformed manifest line is rejected"

# 3. missing lock file: check exits 1 with a repair hint.
cp "$manifest_src" "$manifest"
if SKILLS_LOCK_FILE="$lock" "$install" --manifest "$manifest" --check > "$tmp/o2" 2>&1; then
    fail "missing lock file should exit 1"
fi
grep -q -- '--apply' "$tmp/o2" || fail "missing lock hint does not mention --apply"
pass "missing lock file reports how to install"

# 4. an empty lock reports everything as missing; a full lock is clean.
printf '{"version":3,"skills":{}}\n' > "$lock"
if SKILLS_LOCK_FILE="$lock" "$install" --manifest "$manifest" --check > "$tmp/o3" 2>&1; then
    fail "empty lock should report missing entries"
fi
python3 - "$manifest_src" "$lock" <<'PY'
import json, sys
out = {"version": 3, "skills": {}}
for line in open(sys.argv[1]):
    line = line.strip()
    if not line or line.startswith("#"):
        continue
    src, skill = line.split()
    out["skills"][skill] = {"source": src}
json.dump(out, open(sys.argv[2], "w"))
PY
SKILLS_LOCK_FILE="$lock" "$install" --manifest "$manifest" --check > "$tmp/o4" 2>&1 ||
    fail "full lock should be clean: $(cat "$tmp/o4")"
pass "check compares manifest against the lock file"

# 5. extra installed skills are reported but do not fail.
python3 - "$lock" <<'PY'
import json, sys
p = sys.argv[1]
d = json.load(open(p))
d["skills"]["ad-hoc-skill"] = {"source": "someone/else"}
json.dump(d, open(p, "w"))
PY
SKILLS_LOCK_FILE="$lock" "$install" --manifest "$manifest" --check > "$tmp/o5" 2>&1 ||
    fail "extra skills should not fail the check"
grep -q 'ad-hoc-skill' "$tmp/o5" || fail "extra skill not reported"
pass "unpinned extras are reported, not removed"

# 6. one entry missing is reported by name.
python3 - "$lock" <<'PY'
import json, sys
p = sys.argv[1]
d = json.load(open(p))
d["skills"].pop("tdd", None)
json.dump(d, open(p, "w"))
PY
if SKILLS_LOCK_FILE="$lock" "$install" --manifest "$manifest" --check > "$tmp/o6" 2>&1; then
    fail "missing entry should fail the check"
fi
grep -q 'tdd' "$tmp/o6" || fail "missing entry not named"
pass "missing entry is named"

# 7. --dry-run groups by source and never invokes npx.
SKILLS_LOCK_FILE="$lock" "$install" --manifest "$manifest" --apply --dry-run > "$tmp/o7" 2>&1 ||
    fail "dry-run failed"
grep -c '^npx -y skills@latest add' "$tmp/o7" | grep -qx '3' ||
    fail "expected one npx command per source (3), got: $(cat "$tmp/o7")"
grep -q 'mattpocock/skills.*-s .*code-review' "$tmp/o7" || fail "skill list not comma-joined"
pass "dry-run prints one command per source with joined skill lists"

echo "all agents-skills-install tests passed"
