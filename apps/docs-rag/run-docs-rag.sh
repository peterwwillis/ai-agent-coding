#!/usr/bin/env sh
SCRIPTNAME="docs_rag.py"
SCRIPTDIR="$(dirname "$0")"
SCRIPT="$SCRIPTDIR/$SCRIPTNAME"
cd "$SCRIPTDIR"
exec poetry run "$SCRIPT" "$@"
