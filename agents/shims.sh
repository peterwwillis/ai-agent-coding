#!/bin/sh
# Point every agent's global instruction file at one canonical file.
#
# Existing files are moved aside as <file>.bak-<timestamp>, never deleted.
set -eu

canonical=${AGENTS_MD_FILE:-$HOME/.agents/AGENTS.md}

[ -f "$canonical" ] || {
    echo "no $canonical - copy agents/AGENTS.md there first" >&2
    exit 1
}

for target in \
    "$HOME/.pi/agent/AGENTS.md" \
    "$HOME/.claude/CLAUDE.md" \
    "$HOME/.config/opencode/AGENTS.md" \
    "$HOME/.gemini/GEMINI.md"
do
    mkdir -p "$(dirname "$target")"
    if [ -e "$target" ] && [ ! -L "$target" ]; then
        mv "$target" "$target.bak-$(date +%Y%m%dT%H%M%S)"
        echo "backed up $target"
    fi
    ln -sfn "$canonical" "$target"
    echo "linked $target"
done
