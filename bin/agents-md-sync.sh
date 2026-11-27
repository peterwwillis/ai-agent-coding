#!/bin/sh
# agents-md-sync.sh - install/update global AGENTS.md rule fragments as chunks.
#
# Each fragment in agents/global/*.md is written into the live instruction file
# between a pair of markers:
#
#   <!-- BEGIN AGENTS-SYNC:<fragment-name> -->
#   ...fragment content...
#   <!-- END AGENTS-SYNC:<fragment-name> -->
#
# Only those chunks are rewritten, so hand edits anywhere else in the file
# survive every run. A fragment with no markers yet is appended at the end.
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
repo_root=$(CDPATH= cd -- "$script_dir/.." && pwd)

fragments_dir="$repo_root/agents/global"
target=${AGENTS_MD_FILE:-$HOME/.agents/AGENTS.md}
mode=check
prune=0
seed_from=
seed_empty=0

usage() {
    cat <<'EOF'
Usage: agents-md-sync.sh [options]

Writes the managed rule chunks from agents/global/*.md into the live global
instruction file. Edits outside the AGENTS-SYNC markers are never touched.

Options:
  --check             Report drift and exit non-zero; change nothing (default)
  --apply             Rewrite managed chunks in place (backup first)
  --prune             With --apply, also remove chunks whose fragment is gone
  --dry-run           Show the diff a real run would produce (no changes)
  --file PATH         Live instruction file (default: $AGENTS_MD_FILE or
                      ~/.agents/AGENTS.md)
  --fragments DIR     Fragment directory (default: agents/global)
  --seed-from PATH    If the live file does not exist, copy PATH to it first
  --seed-empty        If the live file does not exist, create it empty (chunks
                      only). Use when the old file's content already lives in
                      the fragments and you want no duplicated legacy text.
  --list              List fragment names in apply order
  -h, --help          This help

Exit status: 0 in sync (or applied), 1 when drift was found in check mode,
2 on usage or consistency errors.
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --check) mode=check ;;
        --apply) mode=apply ;;
        --dry-run) mode=dryrun ;;
        --prune) prune=1 ;;
        --file) [ $# -ge 2 ] || { echo "--file needs a path" >&2; exit 2; }; target=$2; shift ;;
        --fragments) [ $# -ge 2 ] || { echo "--fragments needs a path" >&2; exit 2; }; fragments_dir=$2; shift ;;
        --seed-from) [ $# -ge 2 ] || { echo "--seed-from needs a path" >&2; exit 2; }; seed_from=$2; shift ;;
        --seed-empty) seed_empty=1 ;;
        --list) mode=list ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done

[ -d "$fragments_dir" ] || { echo "no such fragment directory: $fragments_dir" >&2; exit 2; }

fragment_names() {
    for f in "$fragments_dir"/*.md; do
        [ -f "$f" ] || continue
        b=$(basename "$f" .md)
        [ "$b" = "README" ] && continue
        echo "$b"
    done | sort
}

if [ "$mode" = list ]; then
    fragment_names
    exit 0
fi

if [ ! -f "$target" ]; then
    if [ "$seed_empty" -eq 1 ]; then
        mkdir -p "$(dirname -- "$target")"
        : > "$target"
        echo "seeded $target (empty)"
    elif [ -n "$seed_from" ]; then
        [ -f "$seed_from" ] || { echo "no such seed file: $seed_from" >&2; exit 2; }
        mkdir -p "$(dirname -- "$target")"
        cp -p "$seed_from" "$target"
        echo "seeded $target from $seed_from"
    else
        echo "no live instruction file at $target" >&2
        echo "create it with --seed-from <existing AGENTS.md>, or point --file at one" >&2
        exit 2
    fi
fi

tmp_parent=${TMPDIR:-$HOME/.cache/tmp}
mkdir -p "$tmp_parent"
work=$(mktemp -d "$tmp_parent/agents-md-sync.XXXXXX")
cleanup() { rm -rf "$work"; }
trap cleanup EXIT INT TERM

current="$target"
n=0

# apply_fragment <file> <name> <fragment-path> > newfile
# Replaces the named chunk, or appends it when absent. Exits 2 if the chunk is
# open but never closed (refuses to truncate the rest of the file).
apply_fragment() {
    awk -v name="$2" -v frag="$3" '
        BEGIN { inblk = 0; found = 0 }
        $0 == "<!-- BEGIN AGENTS-SYNC:" name " -->" {
            print
            while ((getline line < frag) > 0) print line
            close(frag)
            inblk = 1; found = 1
            next
        }
        inblk && $0 == "<!-- END AGENTS-SYNC:" name " -->" { inblk = 0; print; next }
        inblk { next }
        { print }
        END {
            if (inblk) { exit 3 }
            if (!found) {
                print ""
                print "<!-- BEGIN AGENTS-SYNC:" name " -->"
                while ((getline line < frag) > 0) print line
                close(frag)
                print "<!-- END AGENTS-SYNC:" name " -->"
            }
        }
    ' "$1"
}

# remove_fragment <file> <name> > newfile
remove_fragment() {
    awk -v name="$2" '
        BEGIN { inblk = 0; found = 0 }
        $0 == "<!-- BEGIN AGENTS-SYNC:" name " -->" { inblk = 1; found = 1; next }
        inblk && $0 == "<!-- END AGENTS-SYNC:" name " -->" { inblk = 0; next }
        inblk { next }
        { print }
        END { if (inblk) exit 3 }
    ' "$1"
}

drift=0
new="$work/next.md"
cp "$current" "$new"

for name in $(fragment_names); do
    frag="$fragments_dir/$name.md"
    if ! apply_fragment "$new" "$name" "$frag" > "$work/step.md"; then
        echo "$target: unterminated AGENTS-SYNC:$name marker - refusing to edit" >&2
        exit 2
    fi
    mv "$work/step.md" "$new"
    n=$((n + 1))
done

if [ "$prune" -eq 1 ]; then
    # Names present in the live file but no longer backed by a fragment.
    for name in $(grep -o '<!-- BEGIN AGENTS-SYNC:[A-Za-z0-9._-]* -->' "$new" 2>/dev/null |
                  sed 's/<!-- BEGIN AGENTS-SYNC://; s/ -->//' | sort -u); do
        [ -f "$fragments_dir/$name.md" ] && continue
        if ! remove_fragment "$new" "$name" > "$work/step.md"; then
            echo "$target: unterminated AGENTS-SYNC:$name marker - refusing to edit" >&2
            exit 2
        fi
        mv "$work/step.md" "$new"
        echo "pruned chunk: $name"
    done
fi

if diff -u "$current" "$new" > "$work/diff.txt"; then
    echo "in sync: $target ($n fragments)"
    exit 0
fi

if [ "$mode" = check ] || [ "$mode" = dryrun ]; then
    cat "$work/diff.txt"
    echo "" >&2
    echo "drift: $target would change ($n fragments)" >&2
    exit 1
fi

backup="$target.bak-$(date +%Y%m%dT%H%M%S)"
cp -p "$target" "$backup"
mv "$new" "$target"
trap - EXIT INT TERM
rm -rf "$work"
echo "updated: $target ($n fragments, backup: $backup)"
