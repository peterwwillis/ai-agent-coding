#!/bin/sh
# agents-skills-link.sh - symlink skills authored in this repo into the shared
# skills store (~/.agents/skills) so every agent sees the live repo copy.
#
# Third-party skills are NOT handled here: they come from agents/skills/
# manifest.txt via bin/agents-skills-install.sh.
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
repo_root=$(CDPATH= cd -- "$script_dir/.." && pwd)
src_dir="$repo_root/agents/skills"
dest_dir=${AGENTS_SKILLS_DIR:-$HOME/.agents/skills}

mode=check
replace=0

usage() {
    cat <<'EOF'
Usage: agents-skills-link.sh [options]

Symlinks each authored skill at agents/skills/<name>/ into the shared store
(default ~/.agents/skills/<name>), so editing the live skill edits the repo.

Also validates that every authored SKILL.md has frontmatter whose name matches
its directory and whose description is non-empty.

Options:
  --check         Report only; exit 1 if links are missing or wrong (default)
  --apply         Create/refresh links
  --replace       With --apply, move an existing real skill directory aside
                  (to <name>.pre-link-<timestamp>) and link the repo copy
  --list          List authored skill names
  --dest DIR      Destination store (default: $AGENTS_SKILLS_DIR or
                  ~/.agents/skills)
  -h, --help      This help

Exit status: 0 in sync or applied, 1 pending work in check mode, 2 on a
validation or usage error.
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --check) mode=check ;;
        --apply) mode=apply ;;
        --replace) replace=1 ;;
        --list) mode=list ;;
        --dest) [ $# -ge 2 ] || { echo "--dest needs a path" >&2; exit 2; }; dest_dir=$2; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done

[ -d "$src_dir" ] || { echo "no skills directory: $src_dir" >&2; exit 2; }

skill_names() {
    for d in "$src_dir"/*/; do
        [ -d "$d" ] || continue
        [ -f "$d/SKILL.md" ] || continue
        basename "$d"
    done | sort
}

# validate <name> -> prints an error and returns 1 when frontmatter is wrong.
validate() {
    name=$1
    file="$src_dir/$name/SKILL.md"
    fm_name=$(awk '/^---$/{n++; next} n==1 && /^name:/{sub(/^name:[ ]*/, ""); print; exit}' "$file")
    fm_desc=$(awk '/^---$/{n++; next} n==1 && /^description:/{print; exit}' "$file")
    if [ "$fm_name" != "$name" ]; then
        echo "invalid frontmatter in $file: name '$fm_name' does not match directory '$name'" >&2
        return 1
    fi
    case "$fm_desc" in
        *:*) ;;
        *) echo "invalid frontmatter in $file: missing description" >&2; return 1 ;;
    esac
    return 0
}

names=$(skill_names)
[ -n "$names" ] || { echo "no authored skills yet in $src_dir"; exit 0; }

if [ "$mode" = list ]; then
    printf '%s\n' "$names"
    exit 0
fi

# Validate every skill before touching anything: never half-apply a set.
bad=0
for name in $names; do
    validate "$name" || bad=1
done
[ "$bad" -eq 0 ] || exit 2

pending=0
for name in $names; do
    src="$src_dir/$name"
    dest="$dest_dir/$name"

    if [ -L "$dest" ]; then
        current=$(readlink "$dest")
        if [ "$current" = "$src" ]; then
            printf 'ok\t%s\n' "$name"
        else
            printf 'wrong-link\t%s -> %s\n' "$name" "$current"
            if [ "$mode" = apply ]; then
                ln -sfn "$src" "$dest"
                printf 'relinked\t%s\n' "$name"
            else
                pending=1
            fi
        fi
    elif [ -d "$dest" ]; then
        if [ "$mode" = apply ] && [ "$replace" -eq 1 ]; then
            backup="$dest.pre-link-$(date +%Y%m%dT%H%M%S)"
            mv "$dest" "$backup"
            ln -s "$src" "$dest"
            printf 'replaced\t%s (backup: %s)\n' "$name" "$backup"
        else
            printf 'real-dir\t%s (left alone; --replace to link the repo copy)\n' "$name"
        fi
    elif [ -e "$dest" ]; then
        printf 'not-a-dir\t%s\n' "$name"
        pending=1
    else
        printf 'missing\t%s\n' "$name"
        if [ "$mode" = apply ]; then
            mkdir -p "$dest_dir"
            ln -s "$src" "$dest"
            printf 'linked\t%s\n' "$name"
        else
            pending=1
        fi
    fi
done

# Authored skills live in the repo and must not be committed inside a skill
# directory; report anything else in the store that we do not manage, for
# context only.
if [ -d "$dest_dir" ]; then
    for d in "$dest_dir"/*/; do
        [ -d "$d" ] || continue
        n=$(basename "$d")
        printf '%s\n' "$names" | grep -qx "$n" && continue
        [ -L "$d" ] && continue
        printf 'unmanaged\t%s (installed elsewhere or upstream; not touched)\n' "$n"
    done
fi

if [ "$mode" = check ] && [ "$pending" -eq 1 ]; then
    echo "pending: authored skills need linking; run with --apply" >&2
    exit 1
fi
