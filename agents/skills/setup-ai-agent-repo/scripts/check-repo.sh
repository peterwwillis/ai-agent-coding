#!/bin/sh
# check-repo.sh - verify that a repository is set up for AI agent coding.
#
# Checks the things that silently rot: the instruction file and its required
# sections, the CLAUDE.md pointer, skill frontmatter, the declared quality gate,
# ignored agent/tracker state, markdown TODO lists, relative links, and secrets.
#
# Usage: check-repo.sh [repo-path] [--strict] [--quiet]
#   --strict   treat warnings as failures
#   --quiet    only print problems and the summary
#
# Exit: 0 clean, 1 errors (or warnings with --strict), 2 usage error.
set -eu

repo=.
strict=0
quiet=0

for arg in "$@"; do
    case "$arg" in
        --strict) strict=1 ;;
        --quiet) quiet=1 ;;
        -h|--help)
            sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
            exit 0 ;;
        -*)
            echo "unknown option: $arg" >&2; exit 2 ;;
        *)
            repo=$arg ;;
    esac
done

[ -d "$repo" ] || { echo "not a directory: $repo" >&2; exit 2; }
repo=$(CDPATH= cd -- "$repo" && pwd)

errors=0
warnings=0
ok_count=0

err()  { errors=$((errors + 1));   printf 'error: %s\n' "$*" >&2; }
warn() { warnings=$((warnings + 1)); printf 'warn:  %s\n' "$*" >&2; }
ok()   { ok_count=$((ok_count + 1)); [ "$quiet" -eq 1 ] || printf 'ok:    %s\n' "$*"; }

rel() { printf '%s' "${1#"$repo"/}"; }

is_git=0
if git -C "$repo" rev-parse --is-inside-work-tree > /dev/null 2>&1; then
    is_git=1
    files=$(git -C "$repo" ls-files)
else
    files=$(cd "$repo" && find . -type f -not -path './.git/*' | sed 's|^\./||')
fi

# ---------------------------------------------------------------- AGENTS.md
agents_md=
for candidate in AGENTS.md agents.md; do
    [ -f "$repo/$candidate" ] && { agents_md=$candidate; break; }
done

if [ -z "$agents_md" ]; then
    err "AGENTS.md missing: this is the contract every agent reads first"
else
    ok "$agents_md present"
    lines=$(wc -l < "$repo/$agents_md" | tr -d ' ')
    if [ "$lines" -gt 300 ]; then
        warn "$agents_md is $lines lines; move depth into docs/agents/ and link it"
    elif [ "$lines" -gt 150 ]; then
        warn "$agents_md is $lines lines (target ~150); check that every section earns its place"
    else
        ok "$agents_md is $lines lines"
    fi

    has_section() { grep -qiE "^#+ .*($1)" "$repo/$agents_md"; }

    if has_section 'quick reference|commands|build.*test.*run|getting started'; then
        ok "$agents_md has a quick-reference section"
    else
        warn "$agents_md has no quick-reference section (build/test/run commands)"
    fi

    if grep -qiE 'issue tracking|dingles|github issues|\.scratch|tracker' "$repo/$agents_md"; then
        ok "$agents_md names the issue tracker"
    else
        warn "$agents_md does not say where work is tracked"
    fi

    if grep -qiE 'make[^`]*\b(check|test)\b|npm run [a-z:._-]*(check|test)|just (check|test)|task (check|test)|pre-commit|test suite' "$repo/$agents_md"; then
        ok "$agents_md declares a quality gate"
    else
        warn "$agents_md does not name the command that means green"
    fi

    if has_section 'commit'; then
        ok "$agents_md states commit discipline"
    else
        warn "$agents_md has no commit section"
    fi

    if has_section 'learnings|hard-won|gotchas|traps'; then
        ok "$agents_md has a learnings section"
    else
        warn "$agents_md has no learnings section (add one the first time a bug costs time)"
    fi

    if has_section 'safety|security'; then
        ok "$agents_md has a safety section"
    else
        warn "$agents_md has no safety section"
    fi
fi

# ---------------------------------------------------------------- CLAUDE.md
if [ -f "$repo/CLAUDE.md" ]; then
    if grep -qi 'AGENTS\.md' "$repo/CLAUDE.md"; then
        ok "CLAUDE.md points at AGENTS.md"
    else
        warn "CLAUDE.md exists but does not point at AGENTS.md (two rulebooks drift)"
    fi
elif [ -n "$agents_md" ]; then
    warn "no CLAUDE.md pointer; Claude Code will not read AGENTS.md"
fi

# ----------------------------------------------------------------- skills
if [ -d "$repo/.agents/skills" ]; then
    found=0
    for d in "$repo"/.agents/skills/*/; do
        [ -f "$d/SKILL.md" ] || continue
        found=$((found + 1))
        name=$(basename "$d")
        fm_name=$(awk '/^---$/{n++; next} n==1 && /^name:/{sub(/^name:[ ]*/, ""); print; exit}' "$d/SKILL.md")
        fm_desc=$(awk '/^---$/{n++; next} n==1 && /^description:/{print; exit}' "$d/SKILL.md")
        if [ "$fm_name" != "$name" ]; then
            err "$(rel "$d")SKILL.md: frontmatter name '$fm_name' != directory '$name'"
        elif [ -z "$fm_desc" ]; then
            err "$(rel "$d")SKILL.md: frontmatter has no description"
        else
            ok "skill $(rel "$d")"
        fi
    done
    [ "$found" -gt 0 ] || warn ".agents/skills exists but contains no SKILL.md"
else
    [ "$quiet" -eq 1 ] || printf 'note:  no .agents/skills/ (fine unless the repo has repeatable procedures)\n'
fi

# ------------------------------------------------------------ quality gate
if [ -f "$repo/Makefile" ] && [ -f "$repo/$agents_md" ]; then
    for target in check test; do
        # Only consider the root Makefile: a `make -C <dir> <target>` line is
        # about another Makefile, so it is skipped rather than guessed at.
        if grep -E "make[^\`]*\b$target\b" "$repo/$agents_md" | grep -vqE -- '-C '; then
            if grep -qE "^$target[[:space:]]*:" "$repo/Makefile"; then
                ok "Makefile has a '$target' target (named in $agents_md)"
            else
                err "$agents_md names 'make $target' but the Makefile has no '$target' target"
            fi
        fi
    done
fi

# --------------------------------------------------------------- .gitignore
gi=
[ -f "$repo/.gitignore" ] && gi="$repo/.gitignore"

need_ignore() { # need_ignore <pattern> <why>
    if [ -z "$gi" ]; then
        warn "no .gitignore: agent state and tracker caches are committable"
        return
    fi
    if grep -qxF "$1" "$gi" || grep -qE "^$(printf '%s' "$1" | sed 's/[.[\*^$]/\\&/g')/?$" "$gi"; then
        ok ".gitignore ignores $1"
    else
        warn ".gitignore does not ignore $1 ($2)"
    fi
}

if [ -d "$repo/.dingles" ]; then
    need_ignore ".dingles/issues" "tracker working copy"
    need_ignore ".dingles/state.json" "tracker state cache"
fi
need_ignore ".pi/" "Pi agent state"
[ -d "$repo/.scratch" ] && need_ignore ".scratch/" "local issue tracker"

# ------------------------------------- markdown TODO lists when a tracker exists
tmp_parent=${TMPDIR:-$HOME/.cache/tmp}
mkdir -p "$tmp_parent" 2>/dev/null || tmp_parent=$(dirname "$(mktemp -u)")
work=$(mktemp -d "$tmp_parent/check-repo.XXXXXX")
trap 'rm -rf "$work"' EXIT INT TERM

# `.md` files that are prose for humans, not agent instructions.
prose_md() {
    printf '%s\n' "$files" | grep -E '\.md$' | grep -vE '^(docs/|\.agents/|templates/)'
}

# Files whose relative links are not this repo's links: skill templates and
# section stubs point at placeholders, offline snapshots preserve the origin
# page's links (which never resolve locally).
not_repo_links() {
    grep -vE '^(\.?agents/skills/[^/]+/(templates|sections|scripts)/|docs/offline/|templates/)'
}

# md_links <file>: markdown link targets outside fenced code blocks.
md_links() {
    awk '
        /^[[:space:]]*```/ { fence = !fence; next }
        fence { next }
        { print }
    ' "$1" | grep -oE '\]\([^)[:space:]]+\)' | sed 's/^](//; s/)$//'
}

tracker=0
{ [ -d "$repo/.dingles" ] || [ -f "$repo/docs/agents/issue-tracker.md" ]; } && tracker=1
if [ "$tracker" -eq 1 ]; then
    : > "$work/todos"
    prose_md | while read -r f; do
        [ -f "$repo/$f" ] || continue
        grep -nE '^[[:space:]]*[-*] \[[ ]\]' "$repo/$f" 2>/dev/null | sed "s|^|$f:|" >> "$work/todos" || true
    done
    if [ -s "$work/todos" ]; then
        while IFS= read -r l; do
            warn "markdown TODO list in a tracked repo with a tracker: $l"
        done < "$work/todos"
    else
        ok "no markdown TODO lists outside docs/"
    fi
fi

# --------------------------------------------------------- relative md links
: > "$work/broken-links"
printf '%s\n' "$files" | grep -E '\.md$' | not_repo_links | while read -r f; do
    [ -f "$repo/$f" ] || continue
    dir=$(dirname "$repo/$f")
    md_links "$repo/$f" | while read -r link; do
        case "$link" in
            http://*|https://*|mailto:*|\#*|/*) continue ;;
            *'<'*|*'{'*|*'*'*) continue ;;
        esac
        target=${link%%#*}
        [ -n "$target" ] || continue
        if [ ! -e "$dir/$target" ]; then
            printf '%s: %s\n' "$f" "$link" >> "$work/broken-links"
        fi
    done
done
if [ -s "$work/broken-links" ]; then
    while IFS= read -r l; do err "broken relative link $l"; done < "$work/broken-links"
else
    ok "relative markdown links resolve"
fi

# ------------------------------------------------------------------ secrets
printf '%s\n' "$files" \
    | grep -E '(^|/)(auth\.json|provider-keys\.json|\.env|id_rsa|id_ed25519)$|\.pem$|\.p12$' \
    | grep -vE '\.(example|sample|template)$' > "$work/secrets" || true
if [ -s "$work/secrets" ]; then
    while IFS= read -r f; do
        err "possible secret tracked in git: $f (verify; rename to .example if it holds no value)"
    done < "$work/secrets"
else
    ok "no obvious secret files tracked"
fi

# ------------------------------------------------------------------ summary
printf '\n'
printf 'check-repo: %s — %s ok, %s warning(s), %s error(s)\n' \
    "$(basename "$repo")" "$ok_count" "$warnings" "$errors"

if [ "$errors" -gt 0 ]; then
    exit 1
fi
if [ "$strict" -eq 1 ] && [ "$warnings" -gt 0 ]; then
    echo "check-repo: --strict, warnings treated as errors" >&2
    exit 1
fi
exit 0
