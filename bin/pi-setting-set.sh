#!/bin/sh
# pi-setting-set.sh - make ONE deliberate change to the live Pi settings file.
#
# This is not a settings manager and is not part of agents-install.sh:
# ~/.pi/agent/settings.json belongs to the machine owner, and Pi rewrites parts
# of it itself. The helper exists because some edits (nested paths, array
# append, type coercion) are easy to get wrong by hand.
set -eu

file=${PI_SETTINGS_FILE:-$HOME/.pi/agent/settings.json}
mode=apply
value_type=auto

usage() {
    cat <<'EOF'
Usage: pi-setting-set.sh [options] <key.path> [=|+=|-=] <value>

Examples:
  pi-setting-set.sh defaultThinkingLevel high
  pi-setting-set.sh codemode.mode on
  pi-setting-set.sh packages += npm:pi-subagents
  pi-setting-set.sh packages -= npm:pi-subagents
  pi-setting-set.sh extensions += builtin:mcp

Options:
  --file PATH    Settings file (default: $PI_SETTINGS_FILE or
                 ~/.pi/agent/settings.json)
  --dry-run      Print the resulting JSON instead of writing it
  --string       Treat <value> as a string even if it looks like JSON
  --json         Require <value> to be valid JSON

The file is backed up to <file>.bak-<timestamp> before writing, and the write
is atomic (temp file + rename). Nothing else in the file is touched.
EOF
}

key=
op=
value=
while [ $# -gt 0 ]; do
    case "$1" in
        --file) [ $# -ge 2 ] || { echo "--file needs a path" >&2; exit 2; }; file=$2; shift ;;
        --dry-run) mode=dry ;;
        --string) value_type=string ;;
        --json) value_type=json ;;
        -h|--help) usage; exit 0 ;;
        --) shift; break ;;
        =|+=|-=) op=$1 ;;
        -*) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
        *)
            if [ -z "$key" ]; then key=$1
            elif [ -z "$value" ]; then value=$1
            else echo "unexpected argument: $1" >&2; exit 2
            fi ;;
    esac
    shift
done
while [ $# -gt 0 ]; do
    if [ -z "$key" ]; then key=$1
    elif [ -z "$value" ]; then value=$1
    else echo "unexpected argument: $1" >&2; exit 2
    fi
    shift
done

[ -n "$key" ] || { usage >&2; exit 2; }
[ -n "$value" ] || { echo "missing value" >&2; exit 2; }
op=${op:-=}

[ -n "$key" ] || { echo "empty key path" >&2; exit 2; }
case "$key" in
    *..*|.*|*.) echo "bad key path: $key" >&2; exit 2 ;;
esac

[ -f "$file" ] || { echo "no settings file at $file" >&2; exit 2; }
command -v jq > /dev/null 2>&1 || { echo "jq is required" >&2; exit 2; }

case "$value_type" in
    json)
        printf '%s' "$value" | jq -e . > /dev/null 2>&1 || { echo "value is not valid JSON: $value" >&2; exit 2; }
        jq_value=$value ; json_flag=--argjson ;;
    string) jq_value=$value ; json_flag=--arg ;;
    auto)
        if printf '%s' "$value" | jq -e . > /dev/null 2>&1; then
            jq_value=$value ; json_flag=--argjson
        else
            jq_value=$value ; json_flag=--arg
        fi ;;
esac

case "$op" in
    =)
        filter='($key | split(".")) as $path | setpath($path; $value)'
        ;;
    +=)
        filter='($key | split(".")) as $path | setpath($path; (((getpath($path) // []) + [$value]) | unique))'
        ;;
    -=)
        filter='($key | split(".")) as $path | setpath($path; ((getpath($path) // []) - [$value]))'
        ;;
esac

tmp_parent=${TMPDIR:-$HOME/.cache/tmp}
mkdir -p "$tmp_parent"
tmp=$(mktemp "$tmp_parent/pi-settings.XXXXXX")
trap 'rm -f "$tmp"' EXIT INT TERM

if ! jq --arg key "$key" $json_flag value "$jq_value" \
        "$filter" "$file" > "$tmp" 2> "$tmp.err"; then
    cat "$tmp.err" >&2
    echo "jq could not apply the change; file untouched" >&2
    exit 1
fi

if cmp -s "$file" "$tmp"; then
    echo "no change: $key already has that value"
    exit 0
fi

if [ "$mode" = dry ]; then
    diff -u "$file" "$tmp" || true
    echo "" >&2
    echo "dry run: $file unchanged" >&2
    exit 0
fi

backup="$file.bak-$(date +%Y%m%dT%H%M%S)"
cp -p "$file" "$backup"
mv "$tmp" "$file"
trap - EXIT INT TERM
rm -f "$tmp.err"
echo "updated $key $op $value in $file (backup: $backup)"
