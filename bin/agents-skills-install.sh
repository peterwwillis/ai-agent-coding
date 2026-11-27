#!/bin/sh
# agents-skills-install.sh - install the pinned upstream skills from
# agents/skills/manifest.txt with the agent-agnostic `npx skills` CLI.
#
# Upstream stays the owner of the content: this repo pins source+skill names
# and lets `npx skills` place them in every selected agent's skills directory,
# recording provenance in ~/.agents/.skill-lock.json.
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
repo_root=$(CDPATH= cd -- "$script_dir/.." && pwd)
manifest=${AGENTS_SKILLS_MANIFEST:-$repo_root/agents/skills/manifest.txt}
lock=${SKILLS_LOCK_FILE:-$HOME/.agents/.skill-lock.json}

mode=check
agents=
dryrun=0

usage() {
    cat <<'EOF'
Usage: agents-skills-install.sh [options]

Installs (or checks) the pinned upstream skills in agents/skills/manifest.txt
using `npx skills add <source> --skill <names> --global --yes`.

Options:
  --check            Compare the manifest with ~/.agents/.skill-lock.json and
                     report what is missing (default)
  --apply            Install missing manifest entries
  --dry-run          Print the commands an --apply run would execute
  --agents LIST      Comma-separated agent list for `--agent` (default: let
                     `npx skills` use its last selection or detection; '*' for
                     all agents)
  --list             Print the manifest as source<TAB>skill
  --manifest PATH    Manifest file (default: agents/skills/manifest.txt)
  -h, --help         This help

Exit status: 0 when satisfied, 1 when check mode found missing entries,
2 on usage/tooling errors.
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --check) mode=check ;;
        --apply) mode=apply ;;
        --dry-run) dryrun=1 ;;
        --agents) [ $# -ge 2 ] || { echo "--agents needs a value" >&2; exit 2; }; agents=$2; shift ;;
        --list) mode=list ;;
        --manifest) [ $# -ge 2 ] || { echo "--manifest needs a path" >&2; exit 2; }; manifest=$2; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done

[ -f "$manifest" ] || { echo "no manifest: $manifest" >&2; exit 2; }

# manifest_pairs -> "source<TAB>skill" for every non-comment, non-blank line.
manifest_pairs() {
    awk '
        /^[[:space:]]*#/ { next }
        /^[[:space:]]*$/ { next }
        {
            # tolerate "source skill" as well as "source<TAB>skill"
            if (NF >= 2) { print $1 "\t" $2 }
            else { printf "malformed manifest line %d: %s\n", NR, $0 > "/dev/stderr"; bad = 1 }
        }
        END { exit bad ? 2 : 0 }
    ' "$manifest"
}

pairs=$(manifest_pairs) || exit 2
[ -n "$pairs" ] || { echo "manifest has no entries: $manifest" >&2; exit 2; }

if [ "$mode" = list ]; then
    printf '%s\n' "$pairs"
    exit 0
fi

if [ "$mode" = check ]; then
    [ -f "$lock" ] || {
        echo "no skills lock file at $lock" >&2
        echo "nothing installed yet; run with --apply" >&2
        exit 1
    }
    command -v jq > /dev/null 2>&1 || { echo "jq is required for --check" >&2; exit 2; }

    have=$(jq -r '.skills | to_entries[] | "\(.value.source)\t\(.key)"' "$lock" | sort)
    want=$(printf '%s\n' "$pairs" | sort)

    missing=$(printf '%s\n' "$want" | while IFS="$(printf '\t')" read -r src skill; do
        printf '%s\n' "$have" | grep -qxF "$src$(printf '\t')$skill" || printf '%s\t%s\n' "$src" "$skill"
    done)
    extra=$(printf '%s\n' "$have" | while IFS="$(printf '\t')" read -r src skill; do
        printf '%s\n' "$want" | grep -qxF "$src$(printf '\t')$skill" || printf '%s\t%s\n' "$src" "$skill"
    done)

    if [ -n "$extra" ]; then
        echo "installed but not pinned in the manifest (not removed):" >&2
        printf '%s\n' "$extra" | sed 's/^/  /' >&2
    fi
    if [ -n "$missing" ]; then
        echo "missing from this machine:" >&2
        printf '%s\n' "$missing" | sed 's/^/  /' >&2
        echo "run with --apply to install them" >&2
        exit 1
    fi
    echo "all manifest skills installed ($(printf '%s\n' "$want" | wc -l | tr -d ' ') entries)"
    exit 0
fi

command -v npx > /dev/null 2>&1 || { echo "npx not found; install node/npm first" >&2; exit 2; }

# Group skill names per source so each source is a single npx invocation.
sources=$(printf '%s\n' "$pairs" | cut -f1 | sort -u)
for src in $sources; do
    skills=$(printf '%s\n' "$pairs" | awk -F"$(printf '\t')" -v s="$src" '$1 == s { print $2 }' | paste -sd, -)
    set -- add "$src" -s "$skills" -g -y
    [ -n "$agents" ] && set -- "$@" -a "$agents"
    if [ "$dryrun" -eq 1 ]; then
        printf 'npx -y skills@latest'
        for a in "$@"; do printf ' %s' "$a"; done
        printf '\n'
        continue
    fi
    echo "installing $src: $skills"
    if ! npx -y skills@latest "$@"; then
        echo "failed to install $src" >&2
        exit 1
    fi
done

echo "done: $(printf '%s\n' "$pairs" | wc -l | tr -d ' ') manifest entries"
