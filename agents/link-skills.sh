#!/bin/sh
# Symlink every skill in this directory into the shared skills store.
#
# Usage: ./link-skills.sh [destination]
#   destination defaults to ~/.agents/skills
#   (~/.pi/agent/skills already points there, and every agent that reads
#   ~/.agents/skills sees the same skills)
set -eu

here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
dest=${1:-$HOME/.agents/skills}

mkdir -p "$dest"

for dir in "$here"/skills/*/; do
    [ -f "$dir/SKILL.md" ] || continue
    name=$(basename "$dir")
    if [ -d "$dest/$name" ] && [ ! -L "$dest/$name" ]; then
        mv "$dest/$name" "$dest/$name.bak-$(date +%Y%m%dT%H%M%S)"
        echo "moved existing $dest/$name aside"
    fi
    ln -sfn "${dir%/}" "$dest/$name"
    echo "linked $name -> $dest/$name"
done
